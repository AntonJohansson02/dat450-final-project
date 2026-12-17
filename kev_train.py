import hashlib
import importlib.metadata
import json
import subprocess
import sys
import tomllib
from collections.abc import Callable
from pathlib import Path

import commit


def last_part_that_fits(
    token_ids: list[int],
    decode: Callable[[list[int]], str],
    fits_text: Callable[[str], bool],
    max_state: int,
) -> str:
    keep = max_state - 1
    text = decode(token_ids[-keep:])
    while not fits_text(text):
        keep -= 1
        if keep <= 0:
            raise ValueError("No part of the text fits")
        text = decode(token_ids[-keep:])
    return text


def shorten_request(request: dict, tokenizer, context: dict, max_state: int) -> bool:
    from kev.data import materialize
    from kev.model import fits, user_tokens

    def fits_text(text: str) -> bool:
        candidate = {"state": text, "questions": request["questions"]}
        return fits(materialize(candidate), tokenizer, **context)

    if fits_text(request["state"]):
        return False
    token_ids = user_tokens(tokenizer, request["state"])
    request["state"] = last_part_that_fits(token_ids, tokenizer.decode, fits_text, max_state)
    return True


def check_kev(config: dict, checkpoint_path: Path, kev_dir: Path) -> None:
    head = subprocess.run(["git", "-C", str(kev_dir), "rev-parse", "HEAD"], check=True, capture_output=True, text=True)
    if head.stdout.strip() != config["kev_code_commit"]:
        raise ValueError(f"Kev code is at {head.stdout.strip()}, expected {config['kev_code_commit']}")
    if checkpoint_path.name != config["kev_snapshot"]:
        raise ValueError(f"Kev model is snapshot {checkpoint_path.name}, expected {config['kev_snapshot']}")


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def kernel_versions(config: dict, version: Callable[[str], str]) -> dict[str, str]:
    found = {}
    for package, wanted in config["kernels"].items():
        try:
            found[package] = version(package)
        except importlib.metadata.PackageNotFoundError:
            raise ValueError(f"{package} is missing; install the kernels as the README says") from None
        if found[package].split("+")[0] != wanted:
            raise ValueError(f"{package} is {found[package]}, expected {wanted}")
    return found


def check_new_output(path: Path) -> None:
    if path.exists():
        raise ValueError(f"{path} already exists; use a new output_dir")


def model_flags(meta) -> list[str]:
    flags = [
        "--base",
        meta.base,
        "--base_revision",
        meta.base_revision,
        "--head_dim",
        str(meta.head_dim),
        "--option_isolation",
        str(int(meta.option_isolation)),
        "--special_embeddings",
        str(int(meta.special_embeddings)),
    ]
    return flags


def train_command(config: dict, flags: list[str], data_path: Path, model_dir: Path) -> list[str]:
    command = [sys.executable, "-m", "kev.train"]
    command += ["--data", str(data_path), "--init_from", config["kev"]]
    command += flags
    command += ["--lr", str(config["learning_rate"]), "--epochs", str(config["epochs"])]
    command += ["--batch", str(config["batch"]), "--accum", str(config["accum"])]
    command += ["--weight_decay", str(config["weight_decay"]), "--head_lr", str(config["head_lr"])]
    command += ["--label_smoothing", str(config["label_smoothing"]), "--lora", str(config["lora"])]
    command += ["--length_sort", str(config["length_sort"]), "--max_state", str(config["max_state"])]
    command += ["--dtype", config["dtype"], "--checkpointing", str(config["checkpointing"])]
    command += ["--seed", str(config["seed"]), "--device", "cuda", "--out", str(model_dir)]
    return command


def main() -> None:
    import kev
    from kev.checkpoint import Checkpoint
    from kev.model import load_tokenizer, training_context

    config_path = Path(sys.argv[1])
    config_bytes = config_path.read_bytes()
    config = tomllib.loads(config_bytes.decode("utf-8"))
    code_commit = commit.saved_commit()
    kev_dir = Path(kev.__file__).resolve().parent.parent
    checkpoint = Checkpoint(config["kev"])
    check_kev(config, Path(checkpoint.path), kev_dir)
    if checkpoint.meta.lora != config["lora"]:
        raise ValueError(f"Released Kev has LoRA rank {checkpoint.meta.lora}, config has {config['lora']}")
    kernels = kernel_versions(config, importlib.metadata.version)
    output_dir = Path(config["output_dir"]).resolve()
    check_new_output(output_dir / "model")
    tokenizer = load_tokenizer(checkpoint.meta.base, checkpoint.meta.base_revision)
    context = training_context(config["max_state"])

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / config_path.name).write_bytes(config_bytes)
    (output_dir / "commit.txt").write_text(code_commit + "\n", encoding="utf-8")

    inputs_path = Path(config["inputs"])
    data_path = output_dir / "train.jsonl"
    traces = 0
    shortened = 0
    with inputs_path.open(encoding="utf-8") as source, data_path.open("w", encoding="utf-8") as target:
        for line in source:
            request = json.loads(line)
            if shorten_request(request, tokenizer, context, config["max_state"]):
                shortened += 1
            traces += 1
            target.write(json.dumps(request, ensure_ascii=False) + "\n")
    print(f"{traces} training traces, {shortened} shortened to their last tokens", flush=True)
    run = {"inputs_sha256": file_sha256(inputs_path), "traces": traces, "shortened": shortened, "kernels": kernels}
    (output_dir / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")

    command = train_command(config, model_flags(checkpoint.meta), data_path, output_dir / "model")
    print(" ".join(command), flush=True)
    subprocess.run(command, cwd=kev_dir, check=True)


if __name__ == "__main__":
    main()
