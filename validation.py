from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

import commit
import evaluate
import generate
import kev_train
import split
import traces

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


def validation_records(config: dict) -> tuple[dict, list[dict]]:
    if config["thinking_run"] != "medqa-train":
        raise ValueError("Expected MedQA training traces")
    run, chunks = traces.read_chunks(config["trace_dataset"], config["trace_revision"], config["thinking_run"])
    if not run["enable_thinking"] or run["samples_per_question"] != config["samples"]:
        raise ValueError("Unexpected thinking mode or sample count")
    # Keep token IDs only for candidate validation questions while collecting texts for overlap removal.
    indices = list(range(run["question_count"]))
    _, candidates = split.split_questions(indices, config["validation_share"], config["split_seed"])
    keep = set(candidates)
    questions = [""] * len(indices)
    selected = []
    for chunk in chunks:
        for row in chunk:
            index = row["question_index"]
            if row["sample_index"] == 0:
                questions[index] = row["question"]
            if index in keep:
                del row["output_logprobs"], row["option_logprobs"]
                selected.append(row)
    _, validation, _ = evaluate.validation_split(questions, config)
    selected.sort(key=evaluate.trace_key)
    return run, [row for row in selected if row["question_index"] in validation]


def thinking_ids(record: dict, opening: list[int], closing: int) -> tuple[list[int], bool]:
    tokens = record["output_token_ids"]
    if tokens[:len(opening)] != opening:
        raise ValueError(f"Unexpected thinking prefix at {evaluate.trace_key(record)}")
    if closing in tokens:
        return tokens[len(opening):tokens.index(closing)], True
    return tokens[len(opening):], False


def prepare(config: dict) -> tuple[dict, list[dict], PreTrainedTokenizerBase]:
    from transformers import AutoTokenizer

    run, records = validation_records(config)
    tokenizer = AutoTokenizer.from_pretrained(run["model"], revision=run["model_revision"])
    opening = tokenizer.encode(config["opening"], add_special_tokens=False)
    closing = generate.single_token_id(tokenizer, config["closing"])
    for row in records:
        row["thinking"], row["finished"] = thinking_ids(row, opening, closing)
        del row["output_token_ids"]
    return run, records, tokenizer


def estimate(values: np.ndarray, config: dict) -> dict:
    values = values[np.isfinite(values)]
    if not len(values):
        return {"questions": 0, "estimate": None, "interval": None}
    # These validation runs sampled only eligible questions and used the first random draw too.
    draws = evaluate.bootstrap_indices(len(values), config, config["bootstrap_draws"])
    means = values[draws].mean(axis=1)
    return {"questions": len(values), **evaluate.interval(np.r_[values.mean(), means], config["confidence"])}


def save_config(directory: Path, files: dict[str, bytes], code_commit: str) -> None:
    directory.mkdir(parents=True, exist_ok=False)
    for name, content in files.items():
        (directory / name).write_bytes(content)
    (directory / "commit.txt").write_text(code_commit + "\n", encoding="utf-8")


def save_inputs(path: Path, data: bytes, expected: str, files: dict[str, bytes]) -> None:
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Validation input differs from the original run")
    save_config(path.parent, files, commit.code_commit())
    path.write_bytes(data)


def read_inputs(path: Path, expected: str, count: int) -> list[dict]:
    if kev_train.file_sha256(path) != expected:
        raise ValueError("Validation input differs from the original run")
    with path.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source]
    if len(rows) != count:
        raise ValueError("Unexpected validation size")
    return rows


def check_configs(folder: Path, files: dict[str, bytes]) -> None:
    for name, content in files.items():
        if (folder / name).read_bytes() != content:
            raise ValueError(f"{name} differs from {folder}")


def is_archived_run(folder: Path, files: dict[str, bytes], paths: list[Path], archive_sha256: str) -> bool:
    # Only the original predictions predate saved scoring configs.
    if any((folder / name).exists() for name in files):
        check_configs(folder, files)
        return False
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.read_bytes())
    if digest.hexdigest() != archive_sha256:
        raise ValueError(f"{folder}: missing scoring configs and unknown archive")
    return True


def save_report(directory: Path, results: dict, files: dict[str, bytes]) -> None:
    save_config(directory, files, commit.code_commit())
    data = json.dumps(results, indent=2, allow_nan=False)
    (directory / "results.json").write_text(data + "\n", encoding="utf-8")
    print(data)
