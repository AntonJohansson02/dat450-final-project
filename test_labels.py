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
