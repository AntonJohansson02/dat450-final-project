import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import qwen_stops


class StopTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = {
            "bootstrap_draws": 100, "bootstrap_seed": 0, "confidence": 0.95,
            "probability_tolerance": 1e-6,
            "samples": 2, "questions_per_part": 1, "budgets": [0, 2], "option_letters": ["A", "B"],
        }
        self.question = {
            "question_index": 8, "gold": "A", "prompt": [5],
            "traces": [
                {"sample_index": 0, "answer": "A", "thinking": [6, 7], "finished": True},
                {"sample_index": 1, "answer": None, "thinking": [8, 9, 10], "finished": False},
            ],
        }

    def test_zero_is_shared_and_exact_length_is_finished(self) -> None:
        self.assertEqual(list(qwen_stops.stops(self.question, [0, 2])), [(0, 0), (0, "full"), (1, 2), (1, "full")])

    def test_prompts_exclude_real_answer_and_future_tokens(self) -> None:
        ids = {"open": [1], "empty": [2], "forced": [3], "natural": [4]}
        self.assertEqual(qwen_stops.prompt(self.question, 0, 0, ids), [5, 2])
        self.assertEqual(qwen_stops.prompt(self.question, 1, 2, ids), [5, 1, 8, 9, 3])
        self.assertEqual(qwen_stops.prompt(self.question, 0, "full", ids), [5, 1, 6, 7, 4])
        self.assertEqual(qwen_stops.prompt(self.question, 1, "full", ids), [5, 1, 8, 9, 10, 3])

    def test_accuracy_carries_forward_but_confidence_excludes_finished(self) -> None:
        scores = {
            0: np.log([[[0.5, 0.5], [0.5, 0.5]]]),
            2: np.log([[[np.nan, np.nan], [0.1, 0.9]]]),
            "full": np.log([[[0.8, 0.2], [0.6, 0.4]]]),
        }
        results = qwen_stops.summarize([self.question], scores, self.config)
        self.assertEqual(results["unreadable"], 1)
        self.assertEqual(results["full_agreement_readable"], 1)
        budgets = results["budgets"]
        self.assertEqual(budgets["0"]["confidence_auroc"]["estimate"], 0.5)
        self.assertEqual(budgets["0"]["tied_probes"], 1)
        two = budgets["2"]
        self.assertEqual(two["accuracy"]["estimate"], 0.5)
        self.assertEqual(two["active_traces"], 1)
        self.assertEqual(two["confidence_auroc"]["questions"], 0)
        self.assertEqual(budgets["full"]["confidence_auroc"]["estimate"], 1.0)

    def test_read_requires_each_expected_key_once(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            self.config["output_dir"] = directory
            path = Path(directory) / "results" / "part-00000.jsonl"
            path.parent.mkdir()
            rows = [
                {"question_index": 8, "sample_index": sample, "budget": budget, "logprobs": [-1, -2],
                 "top_token_is_option": sample == 0}
                for sample, budget in [(1, "full"), (0, "full"), (1, 2), (0, 0)]
            ]
            path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            scores, count, outside = qwen_stops.read_scores([self.question], self.config)
            self.assertEqual((count, outside), (4, 2))
            np.testing.assert_equal(scores[0][0, 0], scores[0][0, 1])
            rows[-1] = rows[0]
            path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                qwen_stops.read_scores([self.question], self.config)
