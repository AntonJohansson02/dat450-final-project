import unittest

import numpy as np

import evaluate
import validation


class ValidationTests(unittest.TestCase):
    def test_only_tokens_before_close_are_used(self) -> None:
        row = {"output_token_ids": [10, 11, 42, 12, 72, 73]}
        self.assertEqual(validation.thinking_ids(row, [10, 11], 12), ([42], True))
        row["output_token_ids"] = [10, 11, 42]
        self.assertEqual(validation.thinking_ids(row, [10, 11], 12), ([42], False))

    def test_unexpected_prefix_fails(self) -> None:
        row = {"question_index": 1, "sample_index": 0, "output_token_ids": [11, 42]}
        with self.assertRaises(ValueError):
            validation.thinking_ids(row, [10, 11], 12)

    def test_equal_question_weight_after_prefix_exclusions(self) -> None:
        correct = np.array([[True, False, False]] * 3)
        scores = np.array([[3, 2, 1], [1, 1, np.nan], [np.nan, 2, 3]])
        values = evaluate.within_question(correct, scores)
        np.testing.assert_allclose(values, [1.0, 0.5, np.nan])
        settings = {"bootstrap_draws": 100, "bootstrap_seed": 0, "confidence": 0.95}
        result = validation.estimate(values, settings)
        self.assertEqual(result["estimate"], 0.75)
        self.assertEqual(result["questions"], 2)
        self.assertIsNone(validation.estimate(values[2:], settings)["estimate"])

    def test_main_reader_comparison_requires_complete_scores(self) -> None:
        correct = np.array([[True, False]])
        scores = np.array([[1.0, np.nan]])
        with self.assertRaises(ValueError):
            evaluate.reader_scores(correct, scores, np.array([[0]]))
