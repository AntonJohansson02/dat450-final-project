import json
import sys
from pathlib import Path

import numpy as np

import evaluate
import kev_parts
import validation


def read_view(folder: Path, name: str, rows: list[dict], config: dict, archived: bool) -> dict:
    run = json.loads((folder / f"{name}.run.json").read_text(encoding="utf-8"))
    model = config["models"][folder.name]
    if run["traces_sha256"] != config["trace_sha256"] or run["checkpoint"] != kev_parts.checkpoint_name(model):
        raise ValueError(f"{folder}/{name}: wrong input or checkpoint")
    if not archived:
        options = config["options"] | {"dtype": model["dtype"]}
        kernels = {key: version.split("+")[0] for key, version in run["kernels"].items()}
        if not run["commit"] or run["options"] != options or kernels != model["kernels"]:
            raise ValueError(f"{folder}/{name}: wrong scoring settings")
    keys = set(config["option_letters"]) if name == "knowledge" else {"true", "false"}
    expected = {evaluate.trace_key(row) for row in kev_parts.view_rows(name, rows)}
    values = {}
    with (folder / f"{name}.jsonl").open(encoding="utf-8") as source:
        for line in source:
            result = json.loads(line)
            key = evaluate.trace_key(result)
            if any(type(index) is not int for index in key) or key in values or key not in expected:
                raise ValueError(f"{name}: duplicate or unexpected score {key}")
            probs = result["probabilities"]
            if probs.keys() != keys or not all(type(p) in (int, float) and 0 <= p <= 1 for p in probs.values()):
                raise ValueError(f"{name}: invalid probabilities for {key}")
            if abs(sum(probs.values()) - 1) > config["probability_tolerance"]:
                raise ValueError(f"{name}: probabilities do not sum to one for {key}")
            values[key] = probs
    if len(values) != len(expected) or run["scored"] != len(values) or run["skipped"] != 0:
        raise ValueError(f"{name}: missing scores or wrong count")
    return values


def own_accuracy(rows: list[dict], options: dict, config: dict) -> dict:
    hits = []
    for row in kev_parts.view_rows("knowledge", rows):
        probabilities = options[evaluate.trace_key(row)]
        choice = max(config["option_letters"], key=probabilities.__getitem__)
        hits.append(choice == row["gold"])
    return validation.estimate(np.array(hits), config)


def pair_agreement(scores: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    # Each selected pair is oriented with the preferred option first.
    left = scores[:, :, None]
    right = scores[:, None, :]
    credit = (left > right) + 0.5 * (left == right)
    return evaluate.ratio((credit * pairs).sum(axis=(1, 2)), pairs.sum(axis=(1, 2)))


def wrong_choices(
    correct: np.ndarray, answers: np.ndarray, preference: np.ndarray,
    full: np.ndarray, shorter: np.ndarray, config: dict,
) -> dict:
    wrong = ~correct & np.isin(answers, config["option_letters"])
    pairs = wrong[:, :, None] & wrong[:, None, :] & (answers[:, :, None] != answers[:, None, :])
    preferred = pairs & (preference[:, :, None] > preference[:, None, :])
    reader = pair_agreement(full, preferred)
    length = pair_agreement(shorter, preferred)
    return {
        "pairs": int(preferred.sum()),
        "tied_preferences_excluded": int(pairs.sum() // 2 - preferred.sum()),
        "agreement_with_kev_4b": {
            "kev-4b": validation.estimate(reader, config),
            "shorter": validation.estimate(length, config),
            "kev-4b_minus_shorter": validation.estimate(reader - length, config),
        },
    }


def main() -> None:
    config, files = evaluate.read_config(Path(sys.argv[1]))
    rows = kev_parts.read_inputs(config, files)
    root = Path(config["output_dir"])
    shape = (config["questions"], config["samples"])
    correct = np.array([row["correct"] for row in rows]).reshape(shape)
    answers = np.array([row["answer"] for row in rows], dtype=object).reshape(shape)
    shorter = -np.array([row["output_tokens"] for row in rows]).reshape(shape)
    results = {
        "unreadable": int((~np.isin(answers, config["option_letters"])).sum()),
        "unchanged_middle": sum(kev_parts.build_state("no_middle", row, config) == row["trace"] for row in rows),
    }
    for reader, model in config["models"].items():
        folder = root / reader
        paths = [folder / f"{name}{suffix}" for name in kev_parts.views(config)
                 for suffix in (".jsonl", ".run.json")]
        archived = validation.is_archived_run(folder, files, paths, model["archive_sha256"])
        options = read_view(folder, "knowledge", rows, config, archived)
        scores = {"shorter": shorter}
        for name in config["conditions"]:
            values = read_view(folder, name, rows, config, archived)
            scores[name] = np.array([values[evaluate.trace_key(row)]["true"] for row in rows]).reshape(shape)
        within = {name: evaluate.within_question(correct, values) for name, values in scores.items()}
        results[reader] = {
            "archived": archived,
            "own_accuracy": own_accuracy(rows, options, config),
            "within": {name: validation.estimate(values, config) for name, values in within.items()},
            "differences": {
                f"{first} - {second}": validation.estimate(within[first] - within[second], config)
                for first, second in config["comparisons"]
            },
        }
        if reader == "kev-4b":
            preference = [options[row["question_index"], 0].get(row["answer"], np.nan) for row in rows]
            results["wrong_choices"] = wrong_choices(
                correct, answers, np.array(preference).reshape(shape), scores["full"], shorter, config,
            )
    validation.save_report(root / "report", results, files)


if __name__ == "__main__":
    main()
