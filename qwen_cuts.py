from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import commit
import evaluate
import generate
import labels
import split
import validation

# Qwen's tokenizer writes a line break inside a token as this character.
LINE_BREAK = "Ċ"
RESULTS = "cut_answers.jsonl"


def cut_positions(pieces: list[str], start: int, fractions: list[float], sentence_ends: tuple[str, ...]) -> list[int]:
    ends = [start] + [index + 1 for index in range(start, len(pieces)) if pieces[index].endswith(sentence_ends)]
    cuts = []
    for fraction in fractions:
        target = start + round(fraction * (len(pieces) - start))
        cuts.append(len(pieces) if fraction == 1 else max(end for end in ends if end <= target))
    return cuts


def prepare(config: dict, files: dict[str, bytes]) -> None:
    run, records, tokenizer = validation.prepare(config)
    letters = run["option_letters"]
    if letters != config["option_letters"]:
        raise ValueError("Options differ from generation")
    if (run["model"], run["model_revision"]) != (config["model"]["model"], config["model"]["revision"]):
        raise ValueError("Qwen differs from generation")
    mixed = split.mixed_questions(records, letters)
    opening = tokenizer.encode(config["opening"], add_special_tokens=False)
    sentence_ends = tuple(config["sentence_ends"])
    questions = []
    for row in records:
        if row["question_index"] not in mixed:
            continue
        if row["sample_index"] == 0:
            ids = tokenizer.encode(generate.build_prompt(row, run, tokenizer), add_special_tokens=False)
            if len(ids) != row["prompt_tokens"]:
                raise ValueError(f"Prompt length changed at {row['question_index']}")
            questions.append({"question_index": row["question_index"], "gold": row["gold"], "prompt": ids, "traces": []})
        output = opening + row["thinking"]
        pieces = tokenizer.convert_ids_to_tokens(output)
        cuts = cut_positions(pieces, len(opening), config["fractions"], sentence_ends)
        questions[-1]["traces"].append({
            "sample_index": row["sample_index"],
            "answer": labels.parse_answer(row, letters, True),
            "output": output,
            "cuts": cuts,
            "ends_line": [pieces[cut - 1].endswith(LINE_BREAK) for cut in cuts],
        })
    path = Path(config["output_dir"]) / "questions.jsonl"
    data = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in questions)
    validation.save_inputs(path, data.encode("utf-8"), config["inputs_sha256"], files)


def sequences(question: dict, trace: dict, ids: dict) -> dict[int, list[int]]:
    result = {}
    for cut, ends_line in zip(trace["cuts"], trace["ends_line"], strict=True):
        kept = trace["output"][:cut] + ([] if ends_line else ids["line_break"])
        result[cut] = question["prompt"] + kept + ids["closed"]
    return result


def batches(lengths: list[int], config: dict) -> list[list[int]]:
    order = sorted(range(len(lengths)), key=lambda index: lengths[index])
    result = [[]]
    for index in order:
        size = len(result[-1]) + 1
        longest = lengths[index]
        if result[-1] and (size * longest > config["token_budget"] or size * longest**2 > config["attention_budget"]):
            result.append([])
        result[-1].append(index)
    return result


def score(questions: list[dict], config: dict, files: dict[str, bytes]) -> None:
    code_commit = commit.saved_commit()
    output = Path(config["output_dir"]) / "results"
    if output.exists():
        raise FileExistsError(output)
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    settings = config["model"]
    tokenizer = AutoTokenizer.from_pretrained(settings["model"], revision=settings["revision"])
    model = AutoModelForCausalLM.from_pretrained(
        settings["model"], revision=settings["revision"], torch_dtype=getattr(torch, settings["dtype"]),
    )
    model.to("cuda").eval()
    ids = {
        "closed": tokenizer.encode(config["closing"] + config["answer"], add_special_tokens=False),
        "line_break": tokenizer.encode("\n", add_special_tokens=False),
    }
    options = [generate.single_token_id(tokenizer, " " + letter) for letter in config["option_letters"]]
    run = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "inputs_sha256": config["inputs_sha256"],
        "commit": code_commit,
    }
    validation.save_config(output, files, code_commit)
    (output / "run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    traces = [(question, trace) for question in questions for trace in question["traces"]]
    partial = output / (RESULTS + ".partial")
    with partial.open("w", encoding="utf-8") as target, torch.inference_mode():
        for first in range(0, len(traces), config["traces_per_block"]):
            block = traces[first:first + config["traces_per_block"]]
            prompts = [sequences(question, trace, ids) for question, trace in block]
            flat = [tokens for prompt in prompts for tokens in prompt.values()]
            scores = [None] * len(flat)
            for batch in batches([len(tokens) for tokens in flat], config):
                width = max(len(flat[index]) for index in batch)
                tokens = torch.zeros((len(batch), width), dtype=torch.long)
                mask = torch.zeros((len(batch), width), dtype=torch.long)
                for line, index in enumerate(batch):
                    tokens[line, :len(flat[index])] = torch.tensor(flat[index])
                    mask[line, :len(flat[index])] = 1
                hidden = model.model(input_ids=tokens.to("cuda"), attention_mask=mask.to("cuda")).last_hidden_state
                last = hidden[torch.arange(len(batch)), mask.sum(dim=1) - 1]
                logprobs = torch.log_softmax(model.lm_head(last).float(), dim=-1)[:, options].cpu().tolist()
                for line, index in enumerate(batch):
                    scores[index] = logprobs[line]
            position = 0
            for (question, trace), prompt in zip(block, prompts, strict=True):
                cuts = []
                for cut in prompt:
                    fractions = [f for f, c in zip(config["fractions"], trace["cuts"], strict=True) if c == cut]
                    cuts.append({"fractions": fractions, "cut_tokens": cut, "logprobs": scores[position]})
                    position += 1
                row = {"question_index": question["question_index"], "sample_index": trace["sample_index"], "cuts": cuts}
                target.write(json.dumps(row, allow_nan=False) + "\n")
            print(f"{first + len(block)} traces", flush=True)
    partial.rename(output / RESULTS)


def read_scores(questions: list[dict], config: dict, path: Path) -> np.ndarray:
    fractions = config["fractions"]
    expected = {
        (question["question_index"], trace["sample_index"]): (row, column, trace["cuts"])
        for row, question in enumerate(questions)
        for column, trace in enumerate(question["traces"])
    }
    scores = np.full((len(questions), config["samples"], len(fractions), len(config["option_letters"])), np.nan)
    with path.open(encoding="utf-8") as source:
        for line in source:
            record = json.loads(line)
            key = evaluate.trace_key(record)
            if key not in expected:
                raise ValueError(f"{path}: duplicate or unexpected trace {key}")
            row, column, cuts = expected.pop(key)
            for cut in record["cuts"]:
                values = np.asarray(cut["logprobs"], dtype=float)
                if values.shape != scores.shape[-1:] or not np.isfinite(values).all() or (values > 0).any():
                    raise ValueError(f"Invalid option log probabilities for {key}")
                for fraction in cut["fractions"]:
                    position = fractions.index(fraction)
                    if cuts[position] != cut["cut_tokens"]:
                        raise ValueError(f"Cut position differs for {key} at {fraction}")
                    scores[row, column, position] = values
    if expected or np.isnan(scores).any():
        raise ValueError(f"{path}: missing forced answers")
    return scores


def share(count: np.ndarray, base: np.ndarray, config: dict) -> dict:
    count, base = count.sum(axis=1), base.sum(axis=1)
    draws = evaluate.bootstrap_indices(len(count), config, config["bootstrap_draws"])
    with np.errstate(invalid="ignore", divide="ignore"):
        values = count[draws].sum(axis=1) / base[draws].sum(axis=1)
    estimate = np.r_[count.sum() / base.sum(), values]
    return {"count": int(count.sum()), "of": int(base.sum()), **evaluate.interval(estimate, config["confidence"])}


def paths(questions: list[dict], scores: np.ndarray, config: dict) -> dict[str, np.ndarray]:
    letters = config["option_letters"]
    gold = np.array([letters.index(question["gold"]) for question in questions])[:, None]
    final = np.array([
        [-1 if trace["answer"] is None else letters.index(trace["answer"]) for trace in question["traces"]]
        for question in questions
    ])
    probabilities = np.exp(scores - np.logaddexp.reduce(scores, axis=-1, keepdims=True))
    ordered = np.sort(probabilities, axis=-1)
    pick = scores.argmax(axis=-1)
    on_final = pick == final[:, :, None]
    # Number of cuts, counted back from the full trace, at which the forced answer is the final option.
    held = np.flip(np.cumprod(np.flip(on_final, axis=-1), axis=-1), axis=-1).sum(axis=-1)
    return {
        "gold": gold,
        "final": final,
        "correct": final == gold,
        "pick": pick,
        "confidence": ordered[..., -1],
        "margin": ordered[..., -1] - ordered[..., -2],
        "held": held,
    }


def summarize(questions: list[dict], scores: np.ndarray, config: dict) -> dict:
    values = paths(questions, scores, config)
    pick, final, correct = values["pick"], values["final"], values["correct"]
    percents = [str(round(100 * fraction)) for fraction in config["fractions"]]
    everything = np.ones_like(correct)
    changed = pick[:, :, 1:] != pick[:, :, :-1]
    visited = (pick[..., None] == np.arange(scores.shape[-1])).any(axis=2).sum(axis=-1)
    clear = config["clear_margin"]
    clear_changes = (changed & (values["margin"][:, :, 1:] > clear) & (values["margin"][:, :, :-1] > clear)).sum(axis=-1)
    moved = (final >= 0) & (pick[:, :, 0] != final)
    reached = len(percents) - values["held"]
    reaches = {name: share(moved & (reached == index), moved, config) for index, name in enumerate(percents) if index}
    reaches["never"] = share(moved & (reached == len(percents)), moved, config)
    return {
        "questions": len(questions),
        "answers": int(everything.sum()),
        "unreadable": int((final < 0).sum()),
        "same_at_every_cut": share(~changed.any(axis=-1), everything, config),
        "final_differs_from_start": share(moved, everything, config),
        "reaches_final_option_at": reaches,
        "returns_to_left_option": share(changed.sum(axis=-1) + 1 > visited, everything, config),
        "at_least_two_clear_changes": share(clear_changes >= 2, everything, config),
        "forced_accuracy": {
            name: validation.estimate((pick[:, :, index] == values["gold"]).mean(axis=1), config)
            for index, name in enumerate(percents)
        },
        "confidence_auroc": {
            name: validation.estimate(evaluate.within_question(correct, values["confidence"][:, :, index]), config)
            for index, name in enumerate(percents)
        },
        "held_auroc": validation.estimate(evaluate.within_question(correct, values["held"].astype(float)), config),
    }


def figure_rows(questions: list[dict], scores: np.ndarray, config: dict) -> dict[bool, list[list[int]]]:
    values = paths(questions, scores, config)
    rows = {True: [], False: []}
    for index in range(len(questions)):
        final, gold = values["final"][index], int(values["gold"][index, 0])
        wrong = final[(final >= 0) & (final != gold)]
        if not len(wrong):
            continue
        counts = np.bincount(wrong, minlength=scores.shape[-1])
        # Ties go to the option with the higher probability before any thinking.
        main = max(range(len(counts)), key=lambda option: (counts[option], scores[index, 0, 0, option]))
        for sample in np.flatnonzero(final >= 0):
            path = [0 if option == gold else 1 if option == main else 2 for option in values["pick"][index, sample]]
            rows[bool(values["correct"][index, sample])].append(path)

    def stays_from(path: list[int]) -> int:
        point = len(path) - 1
        while point > 0 and path[point - 1] == path[-1]:
            point -= 1
        return point

    return {ends: sorted(group, key=lambda path: (path[-1], stays_from(path), path)) for ends, group in rows.items()}


def figure(questions: list[dict], scores: np.ndarray, config: dict, files: dict[str, bytes]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    rows = figure_rows(questions, scores, config)
    colors = config["figure"]["colors"]
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "font.serif": config["figure"]["fonts"]})
    fig, axes = plt.subplots(1, 2, figsize=config["figure"]["size"])
    for axis, ends, title in ((axes[0], True, "Ends correct"), (axes[1], False, "Ends wrong")):
        axis.imshow(
            np.array(rows[ends]), aspect="auto", cmap=ListedColormap(colors), vmin=0, vmax=2,
            interpolation="nearest", extent=(-5, 105, len(rows[ends]), 0),
        )
        axis.set_title(f"{title} ({len(rows[ends]):,} answers)", fontsize=8)
        axis.set_xticks([0, 50, 100])
        axis.set_yticks([])
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
    fig.supxlabel("Share of thinking kept (%)", fontsize=8, y=0.04)
    names = ("Correct option", "Main wrong option", "Other option")
    fig.legend(
        handles=[Patch(color=color, label=name) for color, name in zip(colors, names, strict=True)],
        loc="upper center", ncol=3, frameon=False, fontsize=7, handlelength=1.2, columnspacing=0.8,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.9))
    directory = Path(config["output_dir"]) / "figure"
    validation.save_config(directory, files, commit.code_commit())
    fig.savefig(directory / "cut_answers.pdf")


def load_scores(questions: list[dict], config: dict, files: dict[str, bytes]) -> tuple[np.ndarray, dict | None]:
    folder = Path(config["output_dir"]) / "results"
    if validation.is_archived_run(folder, files, [folder / RESULTS], config["archive_sha256"]):
        return read_scores(questions, config, folder / RESULTS), None
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    if run["inputs_sha256"] != config["inputs_sha256"] or not run["commit"]:
        raise ValueError("Wrong scoring input or missing commit")
    return read_scores(questions, config, folder / RESULTS), run


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["prepare", "score", "evaluate", "figure"])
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
        return
    scores, run = load_scores(questions, config, files)
    if args.step == "figure":
        figure(questions, scores, config, files)
        return
    results = summarize(questions, scores, config)
    results["run"] = run
    results["archived"] = run is None
    validation.save_report(Path(config["output_dir"]) / "report", results, files)


if __name__ == "__main__":
    main()
