import unittest

import baselines


def make_record(question_index: int, output: str) -> dict:
    return {"question_index": question_index, "finish_reason": "stop", "output": output}


class AgreementTests(unittest.TestCase):
    letters = ["A", "B", "C", "D"]

    def test_share_of_matching_answers(self) -> None:
        records = [
            make_record(0, "Answer: B"),
            make_record(0, "Answer: B"),
            make_record(0, "Answer: B"),
            make_record(0, "Answer: C"),
            make_record(0, "Some option text"),
        ]
        scores = baselines.agreement_scores(records, self.letters, False, 5)
        self.assertEqual(scores, [0.6, 0.6, 0.6, 0.2, 0.0])

    def test_questions_are_kept_apart(self) -> None:
        records = [
            make_record(0, "Answer: A"),
            make_record(1, "Answer: A"),
            make_record(0, "Answer: A"),
            make_record(1, "Answer: D"),
        ]
        scores = baselines.agreement_scores(records, self.letters, False, 2)
        self.assertEqual(scores, [1.0, 0.5, 1.0, 0.5])

    def test_missing_sample_fails(self) -> None:
        records = [
            make_record(0, "Answer: A"),
            make_record(0, "Answer: A"),
            make_record(1, "Answer: A"),
        ]
        with self.assertRaises(ValueError):
            baselines.agreement_scores(records, self.letters, False, 2)
