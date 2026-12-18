import unittest

import labels


class ParseAnswerTests(unittest.TestCase):
    letters = ["A", "B", "C", "D"]

    def test_answer_after_thinking(self) -> None:
        record = {
            "finish_reason": "stop",
            "output": "<think>Maybe Answer: A</think>\n\nAnswer: C",
        }
        self.assertEqual(labels.parse_answer(record, self.letters, True), "C")

    def test_thinking_without_end_tag(self) -> None:
        record = {"finish_reason": "stop", "output": "<think>So Answer: A"}
        self.assertIsNone(labels.parse_answer(record, self.letters, True))

    def test_letter_must_end_the_line(self) -> None:
        for output in ["Answer: Bacteria", "Answer: C and D", "Answer: B. Some text"]:
            record = {"finish_reason": "stop", "output": output}
            self.assertIsNone(labels.parse_answer(record, self.letters, False))

    def test_last_answer_line_decides(self) -> None:
        record = {"finish_reason": "stop", "output": "Answer: C\nAnswer: B and D"}
        self.assertIsNone(labels.parse_answer(record, self.letters, False))
        record = {"finish_reason": "stop", "output": "Answer: C\nAnswer: B"}
        self.assertEqual(labels.parse_answer(record, self.letters, False), "B")

    def test_line_must_start_with_answer(self) -> None:
        record = {"finish_reason": "stop", "output": "NotAnswer: A"}
        self.assertIsNone(labels.parse_answer(record, self.letters, False))

    def test_answer_without_thinking(self) -> None:
        record = {"finish_reason": "stop", "output": "Answer: B"}
        self.assertEqual(labels.parse_answer(record, self.letters, False), "B")

    def test_truncated_trace(self) -> None:
        record = {"finish_reason": "length", "output": "<think>Answer: A, but wait"}
        self.assertIsNone(labels.parse_answer(record, self.letters, True))

    def test_no_answer_line(self) -> None:
        record = {"finish_reason": "stop", "output": "C. Some option text"}
        self.assertIsNone(labels.parse_answer(record, self.letters, False))


class LabelTests(unittest.TestCase):
    letters = ["A", "B", "C", "D"]

    def test_correct_and_wrong(self) -> None:
        record = {"finish_reason": "stop", "output": "Answer: B", "gold": "B"}
        self.assertTrue(labels.is_correct(record, self.letters, False))
        record["gold"] = "C"
        self.assertFalse(labels.is_correct(record, self.letters, False))

    def test_unparsed_is_wrong(self) -> None:
        record = {"finish_reason": "length", "output": "<think>Answer: B", "gold": "B"}
        self.assertFalse(labels.is_correct(record, self.letters, True))

    def test_no_correct_option_is_wrong(self) -> None:
        record = {"finish_reason": "stop", "output": "Answer: A", "gold": "E"}
        self.assertFalse(labels.is_correct(record, self.letters, False))

    def test_questions_without_a_correct_option_are_left_out(self) -> None:
        records = [{"gold": "A"}, {"gold": "E"}, {"gold": "F"}, {"gold": "D"}]
        kept = labels.records_with_correct_option(records, self.letters)
        self.assertEqual(kept, [records[0], records[3]])

    def test_accuracy_summary(self) -> None:
        records = [
            {"finish_reason": "stop", "output": "Answer: A", "gold": "A"},
            {"finish_reason": "stop", "output": "Answer: B", "gold": "A"},
            {"finish_reason": "stop", "output": "A. Some option text", "gold": "A"},
            {"finish_reason": "length", "output": "Answer: A", "gold": "A"},
        ]
        summary = labels.accuracy_summary(records, self.letters, False)
        expected = {
            "traces": 4,
            "truncated": 1,
            "parsed": 2,
            "accuracy": 0.25,
            "parsed_accuracy": 0.5,
        }
        self.assertEqual(summary, expected)

    def test_no_parsed_answers_fails(self) -> None:
        records = [{"finish_reason": "length", "output": "<think>", "gold": "A"}]
        with self.assertRaises(ValueError):
            labels.accuracy_summary(records, self.letters, True)
