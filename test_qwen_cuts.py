import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import qwen_cuts


class CutTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = {
            "bootstrap_draws": 100, "bootstrap_seed": 0, "confidence": 0.95, "clear_margin": 0.5,
            "samples": 2, "fractions": [0.0, 0.5, 1.0], "option_letters": ["A", "B"],
        }
        self.questions = [
            {
                "question_index": 8, "gold": "A", "prompt": [5],
                "traces": [
                    {"sample_index": 0, "answer": "A", "output": [1, 2, 6, 7], "cuts": [2, 3, 4], "ends_line": [True, False, True]},
                    {"sample_index": 1, "answer": "B", "output": [1, 2, 8, 9], "cuts": [2, 2, 4], "ends_line": [True, True, False]},
                ],
            },
            {
                "question_index": 9, "gold": "B", "prompt": [5],
                "traces": [
                    {"sample_index": 0, "answer": "B", "output": [1, 2, 6], "cuts": [2, 2, 3], "ends_line": [True, True, True]},
                    {"sample_index": 1, "answer": None, "output": [1, 2, 8], "cuts": [2, 2, 3], "ends_line": [True, True, True]},
                ],
            },
        ]

    def test_cuts_move_back_to_a_sentence_end(self) -> None:
        pieces = ["<think>", "Ċ", "A", ".", "B", "Ċ", "C", "D", "."]
        cuts = qwen_cuts.cut_positions(pieces, 2, [0.0, 0.2, 0.3, 0.5, 1.0], (".", "Ċ"))
        self.assertEqual(cuts, [2, 2, 4, 6, 9])

    def test_full_cut_keeps_an_unfinished_sentence(self) -> None:
        self.assertEqual(qwen_cuts.cut_positions(["<think>", "Ċ", "A", "B"], 2, [0.5, 1.0], (".",)), [2, 4])

    def test_sequences_share_equal_cuts_and_end_on_a_line_break(self) -> None:
        ids = {"closed": [3], "line_break": [4]}
        first, second = self.questions[0]["traces"]
        self.assertEqual(
            qwen_cuts.sequences(self.questions[0], first, ids),
            {2: [5, 1, 2, 3], 3: [5, 1, 2, 6, 4, 3], 4: [5, 1, 2, 6, 7, 3]},
        )
        self.assertEqual(qwen_cuts.sequences(self.questions[0], second, ids), {2: [5, 1, 2, 3], 4: [5, 1, 2, 8, 9, 4, 3]})

    def test_batches_keep_every_sequence_within_the_budgets(self) -> None:
        config = {"token_budget": 10, "attention_budget": 1000}
        self.assertEqual(qwen_cuts.batches([4, 2, 6, 3], config), [[1, 3], [0], [2]])

    def write_scores(self, folder: str, rows: list[dict]) -> Path:
        path = Path(folder) / qwen_cuts.RESULTS
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return path

    def score_rows(self) -> list[dict]:
        low, high = float(np.log(0.1)), float(np.log(0.9))
        return [
            {"question_index": 8, "sample_index": 0, "cuts": [
                {"fractions": [0.0], "cut_tokens": 2, "logprobs": [low, high]},
                {"fractions": [0.5], "cut_tokens": 3, "logprobs": [high, low]},
                {"fractions": [1.0], "cut_tokens": 4, "logprobs": [high, low]},
            ]},
            {"question_index": 8, "sample_index": 1, "cuts": [
                {"fractions": [0.0, 0.5], "cut_tokens": 2, "logprobs": [low, high]},
                {"fractions": [1.0], "cut_tokens": 4, "logprobs": [low, high]},
            ]},
            {"question_index": 9, "sample_index": 0, "cuts": [
                {"fractions": [0.0, 0.5], "cut_tokens": 2, "logprobs": [high, low]},
                {"fractions": [1.0], "cut_tokens": 3, "logprobs": [float(np.log(0.4)), float(np.log(0.6))]},
            ]},
            {"question_index": 9, "sample_index": 1, "cuts": [
                {"fractions": [0.0, 0.5], "cut_tokens": 2, "logprobs": [high, low]},
                {"fractions": [1.0], "cut_tokens": 3, "logprobs": [high, low]},
            ]},
        ]

    def test_scores_fill_every_fraction_of_a_shared_cut(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            scores = qwen_cuts.read_scores(self.questions, self.config, self.write_scores(folder, self.score_rows()))
        self.assertEqual(scores.shape, (2, 2, 3, 2))
        np.testing.assert_array_equal(scores[0, 1, 0], scores[0, 1, 1])

    def test_scores_reject_a_moved_cut_and_a_missing_trace(self) -> None:
        moved = self.score_rows()
        moved[0]["cuts"][1]["cut_tokens"] = 4
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "Cut position"):
                qwen_cuts.read_scores(self.questions, self.config, self.write_scores(folder, moved))
            with self.assertRaisesRegex(ValueError, "missing"):
                qwen_cuts.read_scores(self.questions, self.config, self.write_scores(folder, self.score_rows()[:3]))

    def test_summary_follows_each_answer_through_its_cuts(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            scores = qwen_cuts.read_scores(self.questions, self.config, self.write_scores(folder, self.score_rows()))
        result = qwen_cuts.summarize(self.questions, scores, self.config)
        self.assertEqual((result["answers"], result["unreadable"]), (4, 1))
        self.assertEqual(result["same_at_every_cut"]["count"], 2)
        self.assertEqual((result["final_differs_from_start"]["count"], result["final_differs_from_start"]["of"]), (2, 4))
        reaches = result["reaches_final_option_at"]
        self.assertEqual([reaches[name]["count"] for name in ("50", "100", "never")], [1, 1, 0])
        self.assertEqual(result["returns_to_left_option"]["count"], 0)
        self.assertEqual(result["at_least_two_clear_changes"]["count"], 0)
        self.assertEqual([result["forced_accuracy"][name]["estimate"] for name in ("0", "50", "100")], [0.0, 0.25, 0.5])
        self.assertEqual(result["held_auroc"]["estimate"], 0.5)

    def test_figure_rows_mark_the_main_wrong_option(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            scores = qwen_cuts.read_scores(self.questions, self.config, self.write_scores(folder, self.score_rows()))
        rows = qwen_cuts.figure_rows(self.questions, scores, self.config)
        self.assertEqual(rows, {True: [[1, 0, 0]], False: [[1, 1, 1]]})


if __name__ == "__main__":
    unittest.main()
