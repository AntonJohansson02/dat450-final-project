import tempfile
import unittest
from pathlib import Path

import kev_inputs

LETTERS = ["A", "B", "C", "D"]
QUESTION = "Does this reasoning arrive at the right answer?"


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

    def test_questions_without_a_correct_option_are_left_out(self) -> None:
        records = [
            make_record(0, 0, "", "A"),
            make_record(1, 0, "", "E"),
            make_record(2, 0, "", "F"),
            make_record(3, 0, "", "D"),
        ]
        kept = kev_inputs.records_with_correct_option(records, LETTERS)
        self.assertEqual(kept, [records[0], records[3]])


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


if __name__ == "__main__":
    unittest.main()
