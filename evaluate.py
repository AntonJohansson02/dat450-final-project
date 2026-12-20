import argparse
import json
import math
import tomllib
from pathlib import Path

import numpy as np
from datasets import load_dataset
from sklearn.metrics import roc_auc_score

import baselines
import commit
import labels
import split
import traces


def bootstrap_indices(count: int, config: dict, rows: int) -> np.ndarray:
    if config["bootstrap_draws"] < 1 or not 0 < config["confidence"] < 1:
        raise ValueError("Expected positive bootstrap draws and confidence in (0, 1)")
    rng = np.random.default_rng(config["bootstrap_seed"])
    return rng.integers(count, size=(rows, count), dtype=np.int32)


def question_draws(count: int, config: dict) -> np.ndarray:
    draws = bootstrap_indices(count, config, config["bootstrap_draws"] + 1)
    # Row zero gives the observed estimate in the same calculation as the resamples.
    draws[0] = np.arange(count)
    return draws


def interval(values: np.ndarray, confidence: float) -> dict:
    samples = values[1:]
    valid = samples[np.isfinite(samples)]
    tail = (1 - confidence) / 2
    bounds = np.quantile(valid, [tail, 1 - tail]).tolist() if len(valid) else None
    return {
        "estimate": float(values[0]) if np.isfinite(values[0]) else None,
        "interval": bounds,
        "undefined_draws": len(samples) - len(valid),
    }


def ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    result = np.full(len(numerator), np.nan)
    return np.divide(numerator, denominator, where=denominator > 0, out=result)


def answer_logprobs(row: dict) -> list[float] | None:
    # Qwen names its answer at the output token with the most probability on the options.
    table = row["option_logprobs"]
    return max(table, key=np.logaddexp.reduce) if table else None


def gold_ranks(off: list[dict], run: dict) -> np.ndarray:
    letters = run["option_letters"]
    samples = run["samples_per_question"]
    ranks = []
    for start in range(0, len(off), samples):
        rows = [row["answer_logprobs"] for row in off[start : start + samples] if row["answer_logprobs"] is not None]
        if not rows:
            raise ValueError(f"No option probabilities without thinking for question {off[start]['question_index']}")
        # Ties go to the earlier option in config order.
        order = np.argsort(-np.exp(rows).mean(axis=0), kind="stable").tolist()
        ranks.append(order.index(letters.index(off[start]["gold"])))
    return np.array(ranks)


def thinking_comparison(on: list[dict], off: list[dict], run: dict, config: dict) -> dict:
    count = run["question_count"]
    samples = run["samples_per_question"]
    draws = question_draws(count, config)
    correct = {}
    same = {}
    accuracy = {}
    parsed_accuracy = {}
    result = {"questions": count}
    for mode, records, thinking in [("thinking", on, True), ("no_thinking", off, False)]:
        answers = [labels.parse_answer(row, run["option_letters"], thinking) for row in records]
        right = [answer == row["gold"] for answer, row in zip(answers, records, strict=True)]
        parsed = [answer is not None for answer in answers]
        correct[mode] = np.array(right).reshape(count, -1).sum(axis=1)
        readable = np.array(parsed).reshape(count, -1).sum(axis=1)
        total_right = correct[mode][draws].sum(axis=1)
        accuracy[mode] = total_right / len(records)
        parsed_accuracy[mode] = ratio(total_right, readable[draws].sum(axis=1))
        groups = [answers[start : start + samples] for start in range(0, len(answers), samples)]
        same[mode] = np.array([None not in group and len(set(group)) == 1 for group in groups])
        mixed = (correct[mode] > 0) & (correct[mode] < samples)
        by_correct = np.bincount(correct[mode], minlength=samples + 1).tolist()
        result[mode] = {
            "traces": len(records),
            "unparsed": answers.count(None),
            "truncated": sum(row["finish_reason"] == "length" for row in records),
            "mean_output_tokens": sum(row["output_tokens"] for row in records) / len(records),
            "accuracy": interval(accuracy[mode], config["confidence"]),
            "parsed_accuracy": interval(parsed_accuracy[mode], config["confidence"]),
            "same_answer": int(same[mode].sum()),
            "same_answer_share": interval(same[mode][draws].mean(axis=1), config["confidence"]),
            "mixed_share": interval(mixed[draws].mean(axis=1), config["confidence"]),
            "questions_by_correct_answers": by_correct,
            "mixed": sum(by_correct[1:-1]),
            "any_right": sum(by_correct[1:]),
        }

    change = correct["thinking"] - correct["no_thinking"]
    result["better"] = int(np.count_nonzero(change > 0))
    result["worse"] = int(np.count_nonzero(change < 0))
    result["same"] = int(np.count_nonzero(change == 0))
    result["better_by_at_least_three"] = int(np.count_nonzero(change >= 3))
    result["worse_by_at_least_three"] = int(np.count_nonzero(change <= -3))
    all_wrong_before = correct["no_thinking"] == 0
    all_right_before = correct["no_thinking"] == samples
    result["all_wrong_to_some_right"] = int(np.count_nonzero(all_wrong_before & (correct["thinking"] > 0)))
    result["all_right_to_some_wrong"] = int(np.count_nonzero(all_right_before & (correct["thinking"] < samples)))
    result["difference"] = interval(accuracy["thinking"] - accuracy["no_thinking"], config["confidence"])
    result["parsed_difference"] = interval(
        parsed_accuracy["thinking"] - parsed_accuracy["no_thinking"], config["confidence"]
    )
    result["gained"] = interval(np.maximum(change, 0)[draws].sum(axis=1) / len(on), config["confidence"])
    result["lost"] = interval(np.maximum(-change, 0)[draws].sum(axis=1) / len(on), config["confidence"])
    same_change = same["thinking"].astype(int) - same["no_thinking"]
    result["same_answer_difference"] = interval(same_change[draws].mean(axis=1), config["confidence"])
    ranks = gold_ranks(off, run)
    result["by_rank_without_thinking"] = []
    for rank in range(len(run["option_letters"])):
        cell = ranks == rank
        answers = samples * cell[draws].sum(axis=1)
        accuracies = {
            mode: interval(ratio((correct[mode] * cell)[draws].sum(axis=1), answers), config["confidence"])
            for mode in correct
        }
        result["by_rank_without_thinking"].append({"questions": int(cell.sum()), **accuracies})
    return result


def within_question(correct: np.ndarray, scores: np.ndarray) -> np.ndarray:
    values = np.full(len(correct), np.nan)
    for index, row in enumerate(scores):
        usable = np.isfinite(row)
        truth = correct[index, usable]
        if truth.any() and not truth.all():
            values[index] = roc_auc_score(truth, row[usable])
    return values


def reader_scores(correct: np.ndarray, scores: np.ndarray, draws: np.ndarray) -> dict:
    if not np.isfinite(scores).all():
        raise ValueError("Expected finite scores for all traces in the main evaluation")
    best = scores == scores.max(axis=1, keepdims=True)
    credit = (best & correct).sum(axis=1) / best.sum(axis=1)

    mixed = correct.any(axis=1) & ~correct.all(axis=1)
    within = np.nan_to_num(within_question(correct, scores))
    within_draws = ratio(within[draws].sum(axis=1), mixed[draws].sum(axis=1))

    overall = np.full(len(draws), np.nan)
    for index, questions in enumerate(draws):
        truth = correct[questions].ravel()
        if truth.any() and not truth.all():
            overall[index] = roc_auc_score(truth, scores[questions].ravel())
    return {
        "within_auroc": within_draws,
        "overall_auroc": overall,
        "best_of_five": credit[draws].mean(axis=1),
    }


def reader_comparison(correct: np.ndarray, references: dict, kev: dict, config: dict) -> dict:
    draws = question_draws(len(correct), config)
    confidence = config["confidence"]
    all_right = correct.all(axis=1)
    all_wrong = ~correct.any(axis=1)
    result = {
        "questions": len(correct),
        "all_right": int(all_right.sum()),
        "all_wrong": int(all_wrong.sum()),
        "mixed": int((~all_right & ~all_wrong).sum()),
        "random": interval(correct.mean(axis=1)[draws].mean(axis=1), confidence),
        "perfect": interval((~all_wrong)[draws].mean(axis=1), confidence),
        "methods": {},
        "differences": [],
    }
    methods = {}
    for name, scores in references.items():
        values = reader_scores(correct, np.array(scores).reshape(correct.shape), draws)
        methods[name] = values
        result["methods"][name] = {key: interval(value, confidence) for key, value in values.items()}
    for name, scores in kev.items():
        setting = np.array(scores)
        run_values = []
        for run_scores in setting.reshape(-1, *correct.shape):
            run_values.append(reader_scores(correct, run_scores, draws))
        values = {}
        for key in run_values[0]:
            values[key] = np.mean([run[key] for run in run_values], axis=0)
        methods[name] = values
        result["methods"][name] = {key: interval(value, confidence) for key, value in values.items()}
        if setting.ndim == 2:
            for key in values:
                run_estimates = [interval(run[key], confidence)["estimate"] for run in run_values]
                result["methods"][name][key]["runs"] = run_estimates

    previous_tuned = []
    for name in kev:
        comparisons = list(references)
        if name != "untrained":
            if "untrained" in kev:
                comparisons.append("untrained")
            comparisons.extend(previous_tuned)
            previous_tuned.append(name)
        for other in comparisons:
            difference = {"method": name, "reference": other}
            for key, value in methods[name].items():
                difference[key] = interval(value - methods[other][key], confidence)
            result["differences"].append(difference)
    return result


def trace_key(row: dict) -> tuple[int, int]:
    return row["question_index"], row["sample_index"]


def read_kev_scores(path: Path, records: list[dict]) -> list[float]:
    scores = {}
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            row = json.loads(line)
            if not isinstance(row, dict) or not {"question_index", "sample_index", "score"} <= row.keys():
                raise ValueError(f"{path}:{line_number} missing Kev fields")
            key = trace_key(row)
            if any(type(index) is not int for index in key):
                raise ValueError(f"{path}:{line_number} invalid trace indices")
            if key in scores:
                raise ValueError(f"{path} duplicate Kev score for {key}")
            score = row["score"]
            if type(score) not in (int, float) or not math.isfinite(score):
                raise ValueError(f"{path}:{line_number} expected a finite Kev score")
            scores[key] = score
    if scores.keys() != {trace_key(row) for row in records}:
        raise ValueError(f"{path} missing or unexpected Kev scores")
    return [scores[trace_key(row)] for row in records]


def read_kev_answers(path: Path, records: list[dict], letters: list[str]) -> list[float]:
    probabilities = {}
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            row = json.loads(line)
            if not isinstance(row, dict) or not {"question_index", "probabilities"} <= row.keys():
                raise ValueError(f"{path}:{line_number} missing Kev answer fields")
            if row["question_index"] in probabilities:
                raise ValueError(f"{path} duplicate Kev answer for question {row['question_index']}")
            if sorted(row["probabilities"]) != sorted(letters):
                raise ValueError(f"{path}:{line_number} expected probabilities for {letters}")
            probabilities[row["question_index"]] = row["probabilities"]
    if not {row["question_index"] for row in records} <= probabilities.keys():
        raise ValueError(f"{path} missing Kev answers")
    scores = []
    for row in records:
        answer = labels.parse_answer(row, letters, True)
        scores.append(0.0 if answer is None else float(probabilities[row["question_index"]][answer]))
    return scores


def validation_split(questions: list[str], config: dict) -> tuple[set[int], set[int], dict]:
    metamedqa = load_dataset(
        config["metamedqa_dataset"], revision=config["metamedqa_revision"], split=config["metamedqa_split"]
    )
    test_questions = list(metamedqa["question"])
    training, validation = split.split_questions(
        list(range(len(questions))), config["validation_share"], config["split_seed"]
    )
    kept_training, kept_validation = split.remove_overlap(
        questions, test_questions, training, validation, config["overlap_cutoff"]
    )
    counts = {
        "training": len(kept_training),
        "validation": len(kept_validation),
        "removed_training": len(training) - len(kept_training),
        "removed_validation": len(validation) - len(kept_validation),
    }
    return set(kept_training), set(kept_validation), counts


def read_traces(config: dict, name: str, thinking: bool, scored: set[int]) -> tuple[dict, list[dict]]:
    run, chunks = traces.read_chunks(config["trace_dataset"], config["trace_revision"], name)
    if run["enable_thinking"] != thinking or run["samples_per_question"] != 5:
        raise ValueError(f"Unexpected thinking mode or sample count in {name}")
    records = []
    for chunk in chunks:
        selected = [row for row in chunk if row["question_index"] in scored]
        for row, score in zip(selected, baselines.mean_logprob_scores(selected), strict=True):
            row["mean_logprob"] = score
        for row in chunk:
            row["answer_logprobs"] = answer_logprobs(row)
            del row["output_token_ids"], row["output_logprobs"], row["option_logprobs"]
        records.extend(chunk)
    records.sort(key=trace_key)
    return run, records


def read_medqa(config: dict, thinking: bool, validation: set[int]) -> tuple[dict, list[dict]]:
    name = config["thinking_run"] if thinking else config["no_thinking_run"]
    if name not in ("medqa-train", "medqa-train-no-thinking"):
        raise ValueError("Expected the MedQA training runs")
    return read_traces(config, name, thinking, validation)


def check_pairs(on: list[dict], off: list[dict], dataset: str) -> None:
    paired_fields = ("question_index", "sample_index", "question", "options", "gold")
    for first, second in zip(on, off, strict=True):
        if any(first[key] != second[key] for key in paired_fields):
            raise ValueError(f"Mismatched {dataset} runs at {trace_key(first)}")


def read_test(config: dict, option_letters: list[str]) -> tuple[dict, list[dict], list[dict], dict]:
    off_run, off_records = read_traces(config, config["test_no_thinking_run"], False, set())
    off = labels.records_with_correct_option(off_records, option_letters)
    questions = {row["question_index"] for row in off}
    run, on_records = read_traces(config, config["test_run"], True, questions)
    on = labels.records_with_correct_option(on_records, option_letters)
    if run["option_letters"] != option_letters or off_run["option_letters"] != option_letters:
        raise ValueError("Test runs with other option letters")
    check_pairs(on_records, off_records, "MetaMedQA")
    all_questions = {row["question_index"] for row in off_records}
    counts = {"test": len(questions), "test_without_correct_option": len(all_questions) - len(questions)}
    return run | {"question_count": len(questions)}, on, off, counts


def evaluate(config: dict) -> dict:
    evaluated_questions = config["evaluated_questions"]
    if evaluated_questions not in ("validation", "test"):
        raise ValueError("evaluated_questions must be validation or test")
    run, off = read_medqa(config, False, set())
    questions = [row["question"] for row in off if row["sample_index"] == 0]
    training, validation, counts = validation_split(questions, config)
    scored = validation if evaluated_questions == "validation" else set()
    thinking_run, on = read_medqa(config, True, scored)
    if thinking_run["option_letters"] != run["option_letters"]:
        raise ValueError("Mismatched option letters")
    check_pairs(on, off, "MedQA")
    letters = run["option_letters"]
    samples = run["samples_per_question"]
    if evaluated_questions == "validation":
        comparison = thinking_comparison(on, off, run, config)
        evaluated = [row for row in on if row["question_index"] in validation]
    else:
        test_run, test_on, test_off, test_counts = read_test(config, letters)
        counts |= test_counts
        comparison = thinking_comparison(test_on, test_off, test_run, config)
        evaluated = test_on
    train = [row for row in on if row["question_index"] in training]
    train_labels = [labels.is_correct(row, letters, True) for row in train]
    correct = np.array([labels.is_correct(row, letters, True) for row in evaluated]).reshape(-1, samples)
    kev = {}
    for name, paths in config["kev_scores"].items():
        if isinstance(paths, str):
            kev[name] = read_kev_scores(Path(paths), evaluated)
            continue
        if not paths:
            raise ValueError(f"No score files for Kev setting {name}")
        if len(set(paths)) != len(paths):
            raise ValueError(f"Repeated score file for Kev setting {name}")
        kev[name] = [read_kev_scores(Path(path), evaluated) for path in paths]
    references = {
        "agreement": baselines.agreement_scores(evaluated, letters, True, samples),
        "mean_logprob": [row["mean_logprob"] for row in evaluated],
        "length_and_hedging": baselines.length_and_hedge_scores(train, train_labels, evaluated),
    }
    mixed = split.mixed_questions(train, letters)
    sampled = split.sample_questions(training, len(mixed), config["sample_seed"])
    for name, questions in [("tfidf_random", sampled), ("tfidf_mixed", mixed)]:
        rows = [row for row in train if row["question_index"] in questions]
        row_labels = [labels.is_correct(row, letters, True) for row in rows]
        references[name] = baselines.tfidf_scores(rows, row_labels, evaluated, config["tfidf"])
    for name, path in config["kev_answers"].items():
        if name in references:
            raise ValueError(f"Kev answer name {name} is already a baseline")
        references[name] = read_kev_answers(Path(path), evaluated, letters)
    if kev.keys() & references.keys():
        raise ValueError("Kev names must differ from baseline names")
    return {
        "thinking": comparison,
        "split": counts,
        evaluated_questions: reader_comparison(correct, references, kev, config),
    }


def read_config(path: Path) -> tuple[dict, dict[str, bytes]]:
    config_bytes = path.read_bytes()
    config = tomllib.loads(config_bytes.decode("utf-8"))
    split_path = Path(config["split_config"])
    split_bytes = split_path.read_bytes()
    split_config = tomllib.loads(split_bytes.decode("utf-8"))
    repeated = config.keys() & split_config.keys()
    if repeated:
        raise ValueError(f"Settings in both config files: {sorted(repeated)}")
    files = {path.name: config_bytes, split_path.name: split_bytes}
    return split_config | config, files


def display(score: dict) -> str:
    if score["estimate"] is None:
        return "undefined"
    estimate = f"{score['estimate']:.3f}"
    if score["interval"] is None:
        return estimate + " [undefined]"
    lower, upper = score["interval"]
    return f"{estimate} [{lower:.3f}, {upper:.3f}]"


def display_runs(score: dict) -> str:
    estimates = []
    for estimate in score["runs"]:
        estimates.append("undefined" if estimate is None else f"{estimate:.3f}")
    return " ".join(estimates)


def print_summary(results: dict, evaluated_questions: str) -> None:
    thinking = results["thinking"]
    if evaluated_questions == "test":
        print(
            f"MetaMedQA accuracy on {thinking['questions']} test questions; "
            f"{results['split']['test_without_correct_option']} without a correct option among A-D left out"
        )
    else:
        print(f"MedQA accuracy on {thinking['questions']} questions")
    for name in ("thinking", "no_thinking"):
        mode = thinking[name]
        print(f"{name:20} {display(mode['accuracy'])}  parsed only {display(mode['parsed_accuracy'])}")
    print(f"Thinking gain        {display(thinking['difference'])}  parsed only {display(thinking['parsed_difference'])}")
    print(
        f"Better {thinking['better']}, worse {thinking['worse']}, same {thinking['same']}. "
        f"By at least three: {thinking['better_by_at_least_three']} better, "
        f"{thinking['worse_by_at_least_three']} worse."
    )
    for name in ("thinking", "no_thinking"):
        mode = thinking[name]
        same_answer = mode["same_answer"] / thinking["questions"]
        mixed = mode["mixed"] / thinking["questions"]
        any_right = mode["any_right"] / thinking["questions"]
        print(f"{name:20} same answer every time {same_answer:.1%}, mixed {mixed:.1%}, any right {any_right:.1%}")
        print(f"{name:20} mean output tokens {mode['mean_output_tokens']:.0f}")
        print(f"{name:20} same answer {display(mode['same_answer_share'])}, mixed {display(mode['mixed_share'])}")
    print(f"Same answer, change  {display(thinking['same_answer_difference'])}")
    print(f"Gained {display(thinking['gained'])}, lost {display(thinking['lost'])}")
    for rank, cell in enumerate(thinking["by_rank_without_thinking"], start=1):
        print(
            f"Correct option ranked {rank} without thinking, {cell['questions']} questions: "
            f"no_thinking {display(cell['no_thinking'])}, thinking {display(cell['thinking'])}"
        )
    without = thinking["no_thinking"]["questions_by_correct_answers"]
    print(
        f"With thinking, {thinking['all_wrong_to_some_right']} of {without[0]} all-wrong questions get a right answer "
        f"and {thinking['all_right_to_some_wrong']} of {without[-1]} all-right questions get a wrong one."
    )
    readers = results[evaluated_questions]
    print(
        f"\n{evaluated_questions.capitalize()} on {readers['questions']} questions: {readers['mixed']} mixed, "
        f"{readers['all_right']} all right, {readers['all_wrong']} all wrong"
    )
    print(f"Best of five: random {display(readers['random'])}, perfect {display(readers['perfect'])}")
    print(f"{'Method':28} {'Within AUROC':23} {'Overall AUROC':23} Best of five")
    rows = list(readers["methods"].items())
    for difference in readers["differences"]:
        rows.append((f"{difference['method']} - {difference['reference']}", difference))
    for name, values in rows:
        print(
            f"{name:28} {display(values['within_auroc']):23} {display(values['overall_auroc']):23} "
            f"{display(values['best_of_five'])}"
        )
        if "runs" in values["within_auroc"]:
            print(
                f"{'  runs':28} {display_runs(values['within_auroc']):23} {display_runs(values['overall_auroc']):23} "
                f"{display_runs(values['best_of_five'])}"
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    config, config_files = read_config(args.config)
    results = evaluate(config)
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    for name, content in config_files.items():
        (output / name).write_bytes(content)
    (output / "commit.txt").write_text(commit.code_commit() + "\n", encoding="utf-8")
    (output / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{config['confidence']:.0%} intervals from {config['bootstrap_draws']} question resamples")
    print_summary(results, config["evaluated_questions"])
    print(f"Full results and config in {output}")


if __name__ == "__main__":
    main()
