import re


def parse_answer(record: dict, option_letters: list[str], thinking: bool) -> str | None:
    if record["finish_reason"] == "length":
        return None
    answer_text = record["output"]
    if thinking:
        if "</think>" not in answer_text:
            return None
        answer_text = answer_text.split("</think>")[-1]
    answer_lines = []
    for line in answer_text.splitlines():
        if line.startswith("Answer:"):
            answer_lines.append(line)
    if not answer_lines:
        return None
    letters = "".join(option_letters)
    match = re.fullmatch(rf"Answer: ([{letters}])[ \t]*", answer_lines[-1])
    if match is None:
        return None
    return match.group(1)


def is_correct(record: dict, option_letters: list[str], thinking: bool) -> bool:
    return parse_answer(record, option_letters, thinking) == record["gold"]


def records_with_correct_option(records: list[dict], option_letters: list[str]) -> list[dict]:
    selected = []
    for record in records:
        if record["gold"] in option_letters:
            selected.append(record)
    return selected


def accuracy_summary(
    records: list[dict],
    option_letters: list[str],
    thinking: bool,
) -> dict:
    truncated = 0
    parsed = 0
    correct = 0
    for record in records:
        if record["finish_reason"] == "length":
            truncated += 1
        answer = parse_answer(record, option_letters, thinking)
        if answer is None:
            continue
        parsed += 1
        if answer == record["gold"]:
            correct += 1
    if parsed == 0:
        raise ValueError("No parsed answers")
    return {
        "traces": len(records),
        "truncated": truncated,
        "parsed": parsed,
        "accuracy": correct / len(records),
        "parsed_accuracy": correct / parsed,
    }
