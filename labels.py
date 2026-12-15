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
