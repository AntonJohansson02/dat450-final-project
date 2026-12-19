import importlib.metadata
import json
import sys
import tomllib
from pathlib import Path

import commit
import kev_train


def main() -> None:
    import kev
    import torch
    from kev.checkpoint import Checkpoint, LoadOptions
    from kev.data import materialize
    from kev.device import select
    from kev.model import admit

    config_path = Path(sys.argv[1])
    config_bytes = config_path.read_bytes()
    config = tomllib.loads(config_bytes.decode("utf-8"))
    code_commit = commit.saved_commit()
    kev_dir = Path(kev.__file__).resolve().parent.parent
    released = Checkpoint(config["kev"])
    kev_train.check_kev(config, Path(released.path), kev_dir)
    kernels = kev_train.kernel_versions(config, importlib.metadata.version)
    output_dir = Path(config["output_dir"])
    output_path = output_dir / "answers.jsonl"
    kev_train.check_new_output(output_path)

    dtypes = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    options = LoadOptions(
        dtype=dtypes[config["dtype"]],
        merge=config["merge"],
        attn=config["attn"],
        lora_scale=config["lora_scale"],
        temperature=config["temperature"],
        backend=config["backend"],
        cuda_graphs=config["cuda_graphs"],
        fused=config["fused"],
    )
    device = select("cuda", dtype=options.dtype)
    checkpoint = Checkpoint(config["model"])
    tokenizer, model = checkpoint.load(device, options)
    gpu = torch.cuda.get_device_name(0)
    print(f"loaded {checkpoint.path} on {gpu} with {options}", flush=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / config_path.name).write_bytes(config_bytes)
    (output_dir / "commit.txt").write_text(code_commit + "\n", encoding="utf-8")
    inputs_path = Path(config["inputs"])

    questions = 0
    with inputs_path.open(encoding="utf-8") as source, output_path.open("w", encoding="utf-8") as target:
        for line in source:
            row = json.loads(line)
            record = materialize(row["request"])
            probabilities = model.probs(admit(model, tokenizer, record))[0]
            keys = record["questions"][0]["keys"]
            option_probabilities = {}
            for position, key in enumerate(keys):
                option_probabilities[key] = float(probabilities[position])
            answer_row = {"question_index": row["question_index"], "probabilities": option_probabilities}
            target.write(json.dumps(answer_row) + "\n")
            questions += 1
            if questions % 1000 == 0:
                print(f"{questions} questions answered", flush=True)
    print(f"{questions} questions answered", flush=True)
    run = {
        "inputs_sha256": kev_train.file_sha256(inputs_path),
        "questions": questions,
        "gpu": gpu,
        "load_options": repr(options),
        "kernels": kernels,
    }
    (output_dir / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
