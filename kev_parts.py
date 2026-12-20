from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import inspect
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from huggingface_hub import hf_hub_download

import baselines
import commit
import evaluate
import kev_score
import kev_train
import labels
import split
import validation

if TYPE_CHECKING:
    from kev.model import DecisionModel
    from tokenizers import Tokenizer
    from transformers import PreTrainedTokenizerBase

SENTENCE_END = re.compile(r"[.!?]+[\"')\]]*\s+")


def sentence_ends(text: str) -> list[int]:
    return [match.end() for match in SENTENCE_END.finditer(text)]


def ending_start(text: str, characters: int) -> int:
    latest = max(len(text) - characters, 0)
    # Start at a sentence, but never keep more than twice the length.
    allowed = [end for end in sentence_ends(text) if latest - characters <= end <= latest]
    return max(allowed, default=latest)


def without_middle(text: str, characters: int) -> str:
    ends = [0, *sentence_ends(text), len(text)]
    target = (len(text) - characters) / 2
    start = min(ends, key=lambda end: abs(end - target))
    stop = min(ends, key=lambda end: abs(end - start - characters))
    return text[:start] + text[stop:]


def question_text(trace: dict) -> str:
    options = "\n".join(f"{letter}. {text}" for letter, text in trace["options"].items())
    return f"Question:\n{trace['question']}\n\nOptions:\n{options}"


def answer_text(trace: dict) -> str:
    if trace["answer"] is None:
        return "No answer is given."
    option = trace["options"][trace["answer"]].rstrip(".")
    return f"The answer is {trace['answer']}. {option}."


def build_state(condition: str, trace: dict, settings: dict) -> str:
    text = trace["trace"]
    start = ending_start(text, settings["ending_characters"])
    if condition == "full":
        return text
    if condition == "answer":
        return answer_text(trace)
    if condition == "ending":
        return text[start:]
    if condition == "no_ending":
        return text[:start].rstrip()
    if condition == "no_ending_answer":
        return text[:start].rstrip() + " " + answer_text(trace)
    if condition == "no_middle":
        return without_middle(text, len(text) - start)
    if condition == "question_answer":
        return question_text(trace) + "\n\n" + answer_text(trace)
    if condition == "question_trace":
        return question_text(trace) + "\n\nReasoning:\n" + text
    if condition == "knowledge":
        return "Question:\n" + trace["question"]
    if condition.startswith("first_"):
        return trace["first"][condition.removeprefix("first_")]
    raise ValueError(condition)


def build_request(condition: str, trace: dict, settings: dict) -> dict:
    state = build_state(condition, trace, settings)
    if condition == "knowledge":
        question = {
            "type": "choice",
            "instructions": settings["knowledge_question"],
            "criteria": trace["options"],
        }
    else:
        question = {"type": "noul", "instructions": settings["trace_question"]}
    return {"state": state, "questions": {"q": question}}


def checkpoint_name(settings: dict) -> str:
    return settings["model"] + "@" + settings["kev_snapshot"]


def full_trace(text: str, tokenizer: Tokenizer, limit: int) -> str:
    # Match the archived cap on text alone, before Kev adds its state marker.
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    if len(ids) <= limit:
        return text
    return tokenizer.decode(ids[-limit:], skip_special_tokens=False)


def prepare(config: dict, files: dict[str, bytes]) -> None:
    from tokenizers import Tokenizer

    run, records, qwen = validation.prepare(config)
    letters = run["option_letters"]
    if letters != config["option_letters"]:
        raise ValueError("Unexpected validation options")
    mixed = split.mixed_questions(records, letters)
    if len(mixed) != config["questions"]:
        raise ValueError("Unexpected mixed question count")
    model = config["models"]["kev-0.8b"]
    path = hf_hub_download(model["base"], filename="tokenizer.json", revision=model["base_revision"])
    if kev_train.file_sha256(Path(path)) != config["tokenizer_sha256"]:
        raise ValueError("Unexpected Kev tokenizer")
    tokenizer = Tokenizer.from_file(path)
    lines = []
    for record in records:
        if record["question_index"] not in mixed:
            continue
        thinking = record["thinking"]
        first = {
            str(count): qwen.decode(thinking[:count], skip_special_tokens=False, clean_up_tokenization_spaces=False)
            for count in config["archive_prefixes"] if len(thinking) > count
        }
        text = baselines.thinking_text(record).strip()
        row = {
            "question_index": record["question_index"],
            "sample_index": record["sample_index"],
            "correct": labels.is_correct(record, letters, True),
            "answer": labels.parse_answer(record, letters, True),
            "gold": record["gold"],
            "output_tokens": record["output_tokens"],
            "question": record["question"],
            "options": record["options"],
            "trace": full_trace(text, tokenizer, config["max_state"]),
            "first": first,
        }
        lines.append(json.dumps(row, ensure_ascii=False) + "\n")
    path = Path(config["output_dir"]) / "traces.jsonl"
    validation.save_inputs(path, "".join(lines).encode("utf-8"), config["trace_sha256"], files)


def read_inputs(config: dict, files: dict[str, bytes]) -> list[dict]:
    root = Path(config["output_dir"])
    validation.check_configs(root, files)
    return validation.read_inputs(root / "traces.jsonl", config["trace_sha256"], config["questions"] * config["samples"])


def views(config: dict) -> list[str]:
    return ["knowledge", *config["conditions"]]


def view_rows(name: str, rows: list[dict]) -> list[dict]:
    if name == "knowledge":
        return [row for row in rows if row["sample_index"] == 0]
    return rows


def check_kernel(function: Callable, package: str) -> None:
    # Transformers 5.17 wraps both fast and fallback functions. Inspect its selected implementation.
    while hasattr(function, "__wrapped__"):
        implementation = inspect.getclosurevars(function).nonlocals.get("implementation")
        if implementation is not None:
            if implementation.__module__.split(".")[0] == package:
                return
            break
        function = function.__wrapped__
    raise RuntimeError(f"Transformers did not select {package}")


def score_view(
    name: str, rows: list[dict], config: dict, model: DecisionModel,
    tokenizer: PreTrainedTokenizerBase, path: Path,
) -> int:
    import torch
    from kev.api import SystemOneRequest, to_record

    count = 0
    with path.open("x", encoding="utf-8") as target, torch.no_grad():
        for row in rows:
            request = build_request(name, row, config)
            record, info = to_record(SystemOneRequest.model_validate(request))
            result = {
                "question_index": row["question_index"],
                "sample_index": row["sample_index"],
                "probabilities": kev_score.score_record(model, tokenizer, record, info[0]["keys"]),
            }
            target.write(json.dumps(result) + "\n")
            count += 1
    return count


def check_scores(root: Path, settings: dict, samples: int) -> None:
    gaps = []
    for name in settings["conditions"]:
        plain = (root / "check-plain" / f"{name}.jsonl").read_text(encoding="utf-8")
        fast = (root / "check-fast" / f"{name}.jsonl").read_text(encoding="utf-8")
        for left, right in zip(plain.splitlines(), fast.splitlines(), strict=True):
            first = json.loads(left)
            second = json.loads(right)
            if evaluate.trace_key(first) != evaluate.trace_key(second):
                raise ValueError("Mismatched kernel check rows")
            values = first["probabilities"]
            if values.keys() != second["probabilities"].keys():
                raise ValueError("Mismatched kernel check options")
            gaps.append(max(abs(value - second["probabilities"][key]) for key, value in values.items()))
    expected = sum(settings["questions"] * (1 if name == "knowledge" else samples) for name in settings["conditions"])
    if len(gaps) != expected or not all(0 <= gap <= settings["max_difference"] for gap in gaps):
        raise ValueError("Kernel check failed")
    print(f"Checked {len(gaps)} rows. Largest difference {max(gaps):.4f}, mean {sum(gaps) / len(gaps):.4f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["prepare", "kev-0.8b", "kev-4b"])
    parser.add_argument("config", type=Path)
    parser.add_argument("--check", choices=["plain", "fast"])
    args = parser.parse_args()
    if args.check and args.step != "kev-4b":
        parser.error("--check applies to kev-4b")
    config, files = evaluate.read_config(args.config)
    if args.step == "prepare":
        prepare(config, files)
        return
    code_commit = commit.saved_commit()
    rows = read_inputs(config, files)
    settings = config["models"][args.step]
    root = Path(config["output_dir"])
    output = root / (f"check-{args.check}" if args.check else args.step)
    kev_train.check_new_output(output)
    if args.step == "kev-4b" and not args.check:
        for folder in ("check-plain", "check-fast"):
            validation.check_configs(root / folder, files)
        check_scores(root, config["check"], config["samples"])

    import kev
    import torch
    from kev.checkpoint import Checkpoint
    from kev.device import select
    from transformers.models.qwen3_5 import modeling_qwen3_5

    environment = config["models"]["kev-0.8b"] if args.check == "plain" else settings
    kernels = kev_train.kernel_versions(environment, importlib.metadata.version)
    if "fla-core" in kernels:
        check_kernel(modeling_qwen3_5.causal_conv1d_fn, "causal_conv1d")
        check_kernel(modeling_qwen3_5.torch_chunk_gated_delta_rule, "fla")
    elif any(importlib.util.find_spec(name) for name in ("fla", "causal_conv1d")):
        raise ValueError("Use the plain frozen Kev environment")
    torch.manual_seed(config["seed"])
    checkpoint = Checkpoint(checkpoint_name(settings))
    kev_train.check_kev(settings, Path(checkpoint.path), Path(kev.__file__).resolve().parent.parent)
    if (checkpoint.meta.base, checkpoint.meta.base_revision) != (settings["base"], settings["base_revision"]):
        raise ValueError("Unexpected Kev base model")
    options = config["options"] | {"dtype": settings["dtype"]}
    load = kev_score.load_options(options)
    device = select(config["device"], dtype=load.dtype)
    tokenizer, model = checkpoint.load(device, load)
    run = {
        "commit": code_commit,
        "checkpoint": checkpoint_name(settings),
        "traces_sha256": config["trace_sha256"],
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "options": options,
        "kernels": kernels,
    }
    validation.save_config(output, files, code_commit)
    conditions = views(config)
    if args.check:
        rows = rows[:config["check"]["questions"] * config["samples"]]
        conditions = config["check"]["conditions"]
    for name in conditions:
        partial = output / f"{name}.partial"
        scored = score_view(name, view_rows(name, rows), config, model, tokenizer, partial)
        details = run | {"scored": scored, "skipped": 0}
        (output / f"{name}.run.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
        partial.rename(output / f"{name}.jsonl")
        print(f"{name}: {scored} scored", flush=True)
    if args.check == "fast":
        check_scores(root, config["check"], config["samples"])


if __name__ == "__main__":
    main()
