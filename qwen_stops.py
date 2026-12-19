from __future__ import annotations

import argparse
import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

import commit
import evaluate
import generate
import labels
import validation

if TYPE_CHECKING:
    from vllm.tokenizers import TokenizerLike


def prepare(config: dict, files: dict[str, bytes]) -> None:
    run, records, tokenizer = validation.prepare(config)
    letters = run["option_letters"]
    if letters != config["option_letters"]:
        raise ValueError("Options differ from generation")
    if (run["model"], run["model_revision"]) != (config["model"]["model"], config["model"]["revision"]):
        raise ValueError("Qwen differs from generation")
    questions = []
    for row in records:
        if row["sample_index"] == 0:
            prompt = generate.build_prompt(row, run, tokenizer)
            ids = tokenizer.encode(prompt, add_special_tokens=False)
            if len(ids) != row["prompt_tokens"]:
                raise ValueError(f"Prompt length changed at {row['question_index']}")
            questions.append({"traces": [], "question_index": row["question_index"], "gold": row["gold"], "prompt": ids})
        questions[-1]["traces"].append({
            "sample_index": row["sample_index"],
            "answer": labels.parse_answer(row, letters, True),
            "thinking": row["thinking"],
            "finished": row["finished"],
        })
    path = Path(config["output_dir"]) / "questions.jsonl"
    data = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in questions)
    validation.save_inputs(path, data.encode("utf-8"), config["inputs_sha256"], files)


def prompt_tokens(tokenizer: TokenizerLike, config: dict) -> dict:
    opening = config["opening"]
    closed = config["closing"] + config["answer"]
    forced = config["before_close"] + closed
    return {
        "open": tokenizer.encode(opening, add_special_tokens=False),
        "empty": tokenizer.encode(opening + forced, add_special_tokens=False),
        "forced": tokenizer.encode(forced, add_special_tokens=False),
        "natural": tokenizer.encode(closed, add_special_tokens=False),
        "options": [generate.single_token_id(tokenizer, " " + letter) for letter in config["option_letters"]],
    }


def stops(question: dict, budgets: list[int]) -> Iterator[tuple[int, int | str]]:
    for trace in question["traces"]:
        sample = trace["sample_index"]
        for budget in budgets:
            if budget == 0:
                if sample == 0:
                    yield sample, budget
            elif len(trace["thinking"]) > budget:
                yield sample, budget
        yield sample, "full"


def prompt(question: dict, sample: int, budget: int | str, ids: dict) -> list[int]:
    if budget == 0:
        return question["prompt"] + ids["empty"]
    trace = question["traces"][sample]
    start = question["prompt"] + ids["open"]
    if budget == "full":
        suffix = ids["natural"] if trace["finished"] else ids["forced"]
        return start + trace["thinking"] + suffix
    return start + trace["thinking"][:budget] + ids["forced"]


def parts(questions: list[dict], config: dict) -> Iterator[tuple[Path, list[dict]]]:
    size = config["questions_per_part"]
    for first in range(0, len(questions), size):
        path = Path(config["output_dir"]) / "results" / f"part-{first:05d}.jsonl"
        yield path, questions[first:first + size]


def score(questions: list[dict], config: dict, files: dict[str, bytes]) -> None:
    code_commit = commit.saved_commit()
    output = Path(config["output_dir"]) / "results"
    if output.exists():
        raise FileExistsError(output)
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = config["vllm_use_flashinfer_sampler"]
    import torch
    import vllm

    llm = vllm.LLM(**config["model"])
    ids = prompt_tokens(llm.get_tokenizer(), config)
    options = ids["options"]
    sampling = vllm.SamplingParams(logprob_token_ids=options, **config["sampling"])
    run = {
        "gpu": torch.cuda.get_device_name(0),
        "vllm": vllm.__version__,
        "torch": torch.__version__,
        "inputs_sha256": config["inputs_sha256"],
        "commit": code_commit,
    }
    validation.save_config(output, files, code_commit)
    (output / "run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    for path, group in parts(questions, config):
        prompts = []
        keys = []
        for question in group:
            for sample, budget in stops(question, config["budgets"]):
                tokens = prompt(question, sample, budget, ids)
                prompts.append({"prompt_token_ids": tokens})
                keys.append((question["question_index"], sample, budget))
        results = llm.generate(prompts, sampling)
        partial = path.with_suffix(".partial")
        with partial.open("w", encoding="utf-8") as target:
            for key, result in zip(keys, results, strict=True):
                output_token = result.outputs[0]
                scores = output_token.logprobs[0]
                row = {
                    "question_index": key[0],
                    "sample_index": key[1],
                    "budget": key[2],
                    "logprobs": [scores[option].logprob for option in options],
                    "top_token_is_option": output_token.token_ids[0] in options,
                }
                target.write(json.dumps(row, allow_nan=False) + "\n")
        partial.rename(path)
        print(f"{path}: {len(keys)} forced answers", flush=True)


def read_scores(questions: list[dict], config: dict) -> tuple[dict, int, int]:
    shape = (len(questions), config["samples"], len(config["option_letters"]))
    scores = {budget: np.full(shape, np.nan) for budget in [*config["budgets"], "full"]}
    positions = {question["question_index"]: i for i, question in enumerate(questions)}
    count = 0
    outside = 0
    for path, group in parts(questions, config):
        expected = {
            (question["question_index"], sample, budget)
            for question in group
            for sample, budget in stops(question, config["budgets"])
        }
        with path.open(encoding="utf-8") as source:
            for line in source:
                row = json.loads(line)
                question, sample = evaluate.trace_key(row)
                budget = row["budget"]
                key = (question, sample, budget)
                valid_key = type(question) is int and type(sample) is int and type(budget) in (str, int)
                if not valid_key or key not in expected:
                    raise ValueError(f"{path}: duplicate or unexpected score {key}")
                expected.remove(key)
                raw = row["logprobs"]
                if not isinstance(raw, list) or len(raw) != shape[-1] or any(type(v) not in (int, float) for v in raw):
                    raise ValueError(f"Expected numeric option log probabilities for {key}")
                if type(row["top_token_is_option"]) is not bool:
                    raise ValueError(f"Invalid top token flag for {key}")
                outside += not row["top_token_is_option"]
                values = np.asarray(raw, dtype=float)
                if not np.isfinite(values).all() or (values > 0).any():
                    raise ValueError(f"Invalid option log probabilities for {key}")
                if np.exp(values).sum() > 1 + config["probability_tolerance"]:
                    raise ValueError(f"Invalid option log probabilities for {key}")
                if budget == 0:
                    scores[budget][positions[question]] = values
                else:
                    scores[budget][positions[question], sample] = values
                count += 1
        if expected:
            raise ValueError(f"{path}: missing {len(expected)} scores")
    return scores, count, outside


def summarize(questions: list[dict], scores: dict, config: dict) -> dict:
    letters = np.array(config["option_letters"])
    gold = np.array([question["gold"] for question in questions])[:, None]
    final = np.array([[trace["answer"] for trace in question["traces"]] for question in questions])
    correct = final == gold
    readable = np.isin(final, letters)
    forced = letters[scores["full"].argmax(axis=-1)]
    result = {
        "questions": len(questions),
        "unreadable": int((~readable).sum()),
        "readable": int(readable.sum()),
        "full_agreement_readable": float((forced == final)[readable].mean()) if readable.any() else None,
        "budgets": {},
    }
    for budget, raw in scores.items():
        running = np.isfinite(raw[:, :, 0])
        # Once a trace ends, use its full forced choice for accuracy only.
        choice = np.where(running, letters[raw.argmax(axis=-1)], forced)
        active = raw[running]
        maximum = active.max(axis=1)
        confidence = np.full(correct.shape, np.nan)
        confidence[running] = np.exp(maximum - np.logaddexp.reduce(active, axis=1))
        tied = (active == maximum[:, None]).sum(axis=1) > 1
        # The zero-token probe was shared across the samples of each question.
        if budget == 0:
            tied = tied[::config["samples"]]
        result["budgets"][str(budget)] = {
            "accuracy": validation.estimate((choice == gold).mean(axis=1), config),
            "active_traces": int(running.sum()),
            "tied_probes": int(tied.sum()),
            "confidence_auroc": validation.estimate(evaluate.within_question(correct, confidence), config),
        }
    return result


def report(questions: list[dict], config: dict, files: dict[str, bytes]) -> None:
    root = Path(config["output_dir"])
    folder = root / "results"
    paths = [folder / "run.json", *(path for path, _ in parts(questions, config))]
    archived = validation.is_archived_run(folder, files, paths, config["archive_sha256"])
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    if not archived and (run["inputs_sha256"] != config["inputs_sha256"] or not run["commit"]):
        raise ValueError("Wrong scoring input or missing commit")
    scores, count, outside = read_scores(questions, config)
    results = summarize(questions, scores, config)
    results["run"] = run
    results["archived"] = archived
    results["forced_answers"] = count
    results["top_token_outside_options"] = outside
    validation.save_report(root / "report", results, files)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["prepare", "score", "evaluate"])
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    config, files = evaluate.read_config(args.config)
    if args.step == "prepare":
        prepare(config, files)
        return
    path = Path(config["output_dir"]) / "questions.jsonl"
    validation.check_configs(path.parent, files)
    questions = validation.read_inputs(path, config["inputs_sha256"], config["questions"])
    if args.step == "score":
        score(questions, config, files)
    else:
        report(questions, config, files)


if __name__ == "__main__":
    main()
