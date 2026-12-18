import json
import sys
from pathlib import Path

import baselines
import commit
import evaluate
import labels
import split
import traces


def kev_request(record: dict, option_letters: list[str], question: str) -> dict:
    label = labels.is_correct(record, option_letters, thinking=True)
    return {
        "state": baselines.thinking_text(record).strip(),
        "questions": {
            "correct": {
                "type": "noul",
                "instructions": question,
                "label": label,
                "src": record["run_name"],
            }
        },
    }


def answer_request(record: dict, instructions: str) -> dict:
    return {
        "state": record["question"],
        "questions": {
            "answer": {
                "type": "choice",
                "instructions": instructions,
                "criteria": record["options"],
                "label": record["gold"],
                "src": record["run_name"],
            }
        },
    }


def records_of(records: list[dict], questions: set[int]) -> list[dict]:
    selected = []
    for record in records:
        if record["question_index"] in questions:
            selected.append(record)
    return selected


def write_training_file(
    path: Path,
    records: list[dict],
    option_letters: list[str],
    question: str,
) -> int:
    empty = 0
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            request = kev_request(record, option_letters, question)
            if request["state"] == "":
                empty += 1
            file.write(json.dumps(request, ensure_ascii=False) + "\n")
    return empty


def write_scoring_file(
    path: Path,
    records: list[dict],
    option_letters: list[str],
    question: str,
) -> int:
    empty = 0
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            request = kev_request(record, option_letters, question)
            if request["state"] == "":
                empty += 1
            row = {
                "question_index": record["question_index"],
                "sample_index": record["sample_index"],
                "request": request,
            }
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    return empty


def write_answer_file(path: Path, records: list[dict], option_letters: list[str], instructions: str) -> int:
    questions = 0
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            if record["sample_index"] != 0:
                continue
            if list(record["options"]) != option_letters:
                raise ValueError(f"Question {record['question_index']} has options {list(record['options'])}")
            row = {
                "question_index": record["question_index"],
                "request": answer_request(record, instructions),
            }
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
            questions += 1
    return questions


def main() -> None:
    config, config_files = evaluate.read_config(Path(sys.argv[1]))
    run_config, records = evaluate.read_medqa(config, True, set())
    option_letters = run_config["option_letters"]
    question_texts = []
    for record in records:
        if record["sample_index"] == 0:
            question_texts.append(record["question"])
    training_questions, validation_questions, counts = evaluate.validation_split(question_texts, config)
    training = records_of(records, training_questions)
    validation = records_of(records, validation_questions)
    mixed = split.mixed_questions(training, option_letters)
    sampled = split.sample_questions(training_questions, len(mixed), config["sample_seed"])
    test_run, test_records = traces.read_run(config["trace_dataset"], config["trace_revision"], config["test_run"])
    if test_run["option_letters"] != option_letters or not test_run["enable_thinking"]:
        raise ValueError("Test run with other option letters or without thinking")
    test = labels.records_with_correct_option(test_records, option_letters)
    test_questions = set()
    for record in test:
        test_questions.add(record["question_index"])
    all_test_questions = set()
    for record in test_records:
        all_test_questions.add(record["question_index"])
    left_out_questions = all_test_questions - test_questions
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, content in config_files.items():
        (output_dir / name).write_bytes(content)
    (output_dir / "commit.txt").write_text(commit.code_commit() + "\n", encoding="utf-8")
    question = config["question"]
    training_mixed = records_of(training, mixed)
    training_random = records_of(training, sampled)
    empty_mixed = write_training_file(output_dir / "train-mixed.jsonl", training_mixed, option_letters, question)
    empty_random = write_training_file(output_dir / "train-random.jsonl", training_random, option_letters, question)
    empty_validation = write_scoring_file(output_dir / "validation.jsonl", validation, option_letters, question)
    empty_test = write_scoring_file(output_dir / "test.jsonl", test, option_letters, question)
    answer_question = config["answer_question"]
    answer_validation = write_answer_file(
        output_dir / "answers-validation.jsonl", validation, option_letters, answer_question
    )
    answer_test = write_answer_file(output_dir / "answers-test.jsonl", test, option_letters, answer_question)
    print(f"split: {counts}")
    print(f"train-mixed.jsonl: {len(mixed)} questions, {len(training_mixed)} traces")
    print(f"train-random.jsonl: {len(sampled)} questions, {len(training_random)} traces")
    print(f"validation.jsonl: {len(validation_questions)} questions, {len(validation)} traces")
    print(f"test.jsonl: {len(test_questions)} questions, {len(test)} traces")
    print(f"test questions left out without a correct option: {len(left_out_questions)}")
    print(f"answers-validation.jsonl: {answer_validation} questions")
    print(f"answers-test.jsonl: {answer_test} questions")
    print(f"empty thinking texts: {empty_mixed} mixed, {empty_random} random, {empty_validation} validation, {empty_test} test")


if __name__ == "__main__":
    main()
