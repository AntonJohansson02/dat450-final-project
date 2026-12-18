import json
import tempfile
import unittest
from pathlib import Path

import kev_inputs

LETTERS = ["A", "B", "C", "D"]
QUESTION = "Does this reasoning arrive at the right answer?"
ANSWER_QUESTION = "Which option is the correct answer to this medical question?"


def make_record(question_index: int, sample_index: int, output: str, gold: str) -> dict:
    return {
        "question_index": question_index,
        "sample_index": sample_index,
        "finish_reason": "stop",
        "output": output,
        "gold": gold,
        "run_name": "test-run",
    }


class KevRequestTests(unittest.TestCase):
    def test_state_is_the_thinking_text_only(self) -> None:
        output = "<think>\nFever points to B.\n</think>\n\nAnswer: B"
        record = make_record(0, 0, output, "B")
        request = kev_inputs.kev_request(record, LETTERS, QUESTION)
        self.assertEqual(request["state"], "Fever points to B.")
        self.assertEqual(request["questions"]["correct"]["instructions"], QUESTION)
        self.assertTrue(request["questions"]["correct"]["label"])

    def test_wrong_answer_is_labelled_false(self) -> None:
        record = make_record(0, 0, "<think>So it is C.</think>\n\nAnswer: C", "B")
        request = kev_inputs.kev_request(record, LETTERS, QUESTION)
        self.assertFalse(request["questions"]["correct"]["label"])

    def test_cut_off_trace_keeps_its_text_and_is_labelled_false(self) -> None:
        record = make_record(0, 0, "<think>Fever points to B, but", "B")
        record["finish_reason"] = "length"
        request = kev_inputs.kev_request(record, LETTERS, QUESTION)
        self.assertEqual(request["state"], "Fever points to B, but")
        self.assertFalse(request["questions"]["correct"]["label"])


class RecordsOfTests(unittest.TestCase):
    def test_records_of_keeps_all_traces_of_the_chosen_questions(self) -> None:
        records = [
            make_record(0, 0, "", "A"),
            make_record(0, 1, "", "A"),
            make_record(1, 0, "", "A"),
        ]
        self.assertEqual(kev_inputs.records_of(records, {0}), records[:2])


class WriteFileTests(unittest.TestCase):
    def test_empty_thinking_texts_are_written_and_counted(self) -> None:
        records = [
            make_record(0, 0, "<think>Fever points to B.</think>\n\nAnswer: B", "B"),
            make_record(0, 1, "<think>\n\n</think>\n\nAnswer: C", "B"),
        ]
        with tempfile.TemporaryDirectory() as folder:
            training_path = Path(folder) / "train.jsonl"
            scoring_path = Path(folder) / "validation.jsonl"
            empty_training = kev_inputs.write_training_file(training_path, records, LETTERS, QUESTION)
            empty_scoring = kev_inputs.write_scoring_file(scoring_path, records, LETTERS, QUESTION)
            training_lines = training_path.read_text(encoding="utf-8").splitlines()
            scoring_lines = scoring_path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(empty_training, 1)
        self.assertEqual(empty_scoring, 1)
        self.assertEqual(len(training_lines), 2)
        self.assertEqual(len(scoring_lines), 2)



class AnswerFileTests(unittest.TestCase):
    def test_one_request_per_question_with_the_question_and_options(self) -> None:
        options = {"A": "Aspirin", "B": "Heparin", "C": "Warfarin", "D": "Rest"}
        records = []
        for question_index in (3, 7):
            for sample_index in range(2):
                record = make_record(question_index, sample_index, "<think>Hidden.</think>\n\nAnswer: A", "C")
                record["question"] = f"Case {question_index}"
                record["options"] = options
                records.append(record)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "answers.jsonl"
            questions = kev_inputs.write_answer_file(path, records, LETTERS, ANSWER_QUESTION)
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(questions, 2)
        self.assertEqual([row["question_index"] for row in rows], [3, 7])
        request = rows[1]["request"]
        self.assertEqual(request["state"], "Case 7")
        answer = request["questions"]["answer"]
        self.assertEqual(answer["type"], "choice")
        self.assertEqual(answer["instructions"], ANSWER_QUESTION)
        self.assertEqual(answer["criteria"], options)
        self.assertEqual(answer["label"], "C")

    def test_other_options_fail(self) -> None:
        record = make_record(0, 0, "", "A")
        record["question"] = "Case"
        record["options"] = {"A": "Aspirin", "B": "Heparin", "C": "Warfarin", "D": "Rest", "E": "None of the above"}
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "has options"):
                kev_inputs.write_answer_file(Path(folder) / "answers.jsonl", [record], LETTERS, ANSWER_QUESTION)


if __name__ == "__main__":
    unittest.main()
