from __future__ import annotations

import importlib.metadata
import json
import math
import sys
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING

import commit
import kev_train

if TYPE_CHECKING:
    from kev.checkpoint import LoadOptions
    from kev.model import DecisionModel
    from transformers import PreTrainedTokenizerBase


def load_options(config: dict) -> LoadOptions:
    import torch
    from kev.checkpoint import LoadOptions

    dtypes = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    return LoadOptions(
        dtype=dtypes[config["dtype"]],
        merge=config["merge"],
        attn=config["attn"],
        lora_scale=config["lora_scale"],
        temperature=config["temperature"],
        backend=config["backend"],
        cuda_graphs=config["cuda_graphs"],
        fused=config["fused"],
    )


def score_record(
    model: DecisionModel, tokenizer: PreTrainedTokenizerBase, record: dict, keys: list[str],
) -> dict[str, float]:
    from kev.model import admit

    values = model.probs(admit(model, tokenizer, record))[0].double().tolist()
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Nonfinite Kev probability")
    return dict(zip(keys, values, strict=True))


def main() -> None:
    import kev
    import torch
    from kev.checkpoint import Checkpoint
    from kev.data import materialize
    from kev.device import select
    from kev.model import training_context

    config_path = Path(sys.argv[1])
    config_bytes = config_path.read_bytes()
    config = tomllib.loads(config_bytes.decode("utf-8"))
    code_commit = commit.saved_commit()
    kev_dir = Path(kev.__file__).resolve().parent.parent
    released = Checkpoint(config["kev"])
    kev_train.check_kev(config, Path(released.path), kev_dir)
    kernels = kev_train.kernel_versions(config, importlib.metadata.version)
    output_dir = Path(config["output_dir"])
    output_path = output_dir / "scores.jsonl"
    kev_train.check_new_output(output_path)

    options = load_options(config)
    device = select("cuda", dtype=options.dtype)
    checkpoint = Checkpoint(config["model"])
    tokenizer, model = checkpoint.load(device, options)
    context = training_context(config["max_state"])
    gpu = torch.cuda.get_device_name(0)
    print(f"loaded {checkpoint.path} on {gpu} with {options}", flush=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / config_path.name).write_bytes(config_bytes)
    (output_dir / "commit.txt").write_text(code_commit + "\n", encoding="utf-8")
    inputs_path = Path(config["inputs"])

    traces = 0
    shortened = 0
    with inputs_path.open(encoding="utf-8") as source, output_path.open("w", encoding="utf-8") as target:
        for line in source:
            row = json.loads(line)
            request = row["request"]
            if kev_train.shorten_request(request, tokenizer, context, config["max_state"]):
                shortened += 1
            record = materialize(request)
            probabilities = score_record(model, tokenizer, record, record["questions"][0]["keys"])
            score_row = {
                "question_index": row["question_index"],
                "sample_index": row["sample_index"],
                "score": probabilities["true"],
            }
            target.write(json.dumps(score_row) + "\n")
            traces += 1
            if traces % 1000 == 0:
                print(f"{traces} traces scored", flush=True)
    print(f"{traces} traces scored, {shortened} shortened to their last tokens", flush=True)
    run = {
        "inputs_sha256": kev_train.file_sha256(inputs_path),
        "traces": traces,
        "shortened": shortened,
        "gpu": gpu,
        "load_options": repr(options),
        "kernels": kernels,
    }
    (output_dir / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
