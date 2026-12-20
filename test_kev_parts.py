import unittest
from types import SimpleNamespace

import numpy as np

import evaluate_kev_parts
import kev_parts


class TraceViews(unittest.TestCase):
    def setUp(self) -> None:
        self.config = {"trace_question": "Right?", "knowledge_question": "Choose", "ending_characters": 5}
        self.row = {
            "question": "Case", "options": {"A": "One", "B": "Two."}, "answer": "B", "gold": "A",
            "correct": False, "trace": "Case facts. Answer B. Last.", "first": {"2": "Case facts"},
        }

    def test_trace_and_choice_are_separate(self) -> None:
        full = kev_parts.build_request("full", self.row, self.config)
        self.assertEqual(full, {
            "state": self.row["trace"], "questions": {"q": {"type": "noul", "instructions": "Right?"}},
        })
        choice = kev_parts.build_request("knowledge", self.row, self.config)
        self.assertEqual(choice["state"], "Question:\nCase")
        self.assertEqual(choice["questions"]["q"], {
            "type": "choice", "instructions": "Choose", "criteria": self.row["options"],
        })
        self.assertEqual(kev_parts.build_state("answer", self.row, self.config), "The answer is B. Two.")
        self.assertEqual(kev_parts.answer_text(self.row | {"answer": None}), "No answer is given.")

    def test_question_and_trace_excludes_the_separate_answer(self) -> None:
        request = kev_parts.build_request("question_trace", self.row, self.config)
        self.assertEqual(
            request["state"],
            "Question:\nCase\n\nOptions:\nA. One\nB. Two.\n\nReasoning:\nCase facts. Answer B. Last.",
        )
        self.assertEqual(request["questions"]["q"], {"type": "noul", "instructions": "Right?"})

    def test_own_accuracy_counts_each_question_once_and_breaks_ties_in_option_order(self) -> None:
        config = {
            "option_letters": ["A", "B"], "conditions": ["question_answer", "question_trace"],
            "bootstrap_draws": 100, "bootstrap_seed": 0, "confidence": 0.95,
        }
        self.assertEqual(kev_parts.views(config), ["knowledge", "question_answer", "question_trace"])
        rows = [
            {"question_index": question, "sample_index": sample, "gold": "A"}
            for question in (3, 7) for sample in (0, 1)
        ]
        options = {(3, 0): {"B": 0.5, "A": 0.5}, (7, 0): {"A": 0.2, "B": 0.8}}
        result = evaluate_kev_parts.own_accuracy(rows, options, config)
        self.assertEqual(result["questions"], 2)
        self.assertEqual(result["estimate"], 0.5)

    def test_sentence_boundary_and_replacement(self) -> None:
        self.assertEqual(kev_parts.build_state("ending", self.row, self.config), "Last.")
        self.assertEqual(kev_parts.build_state("no_ending", self.row, self.config), "Case facts. Answer B.")
        self.assertEqual(kev_parts.without_middle("Why. Mid. Last.", 5), "Why. Last.")
        self.assertEqual(kev_parts.build_state("no_ending_answer", self.row, self.config),
                         "Case facts. Answer B. The answer is B. Two.")

    def test_missing_prefix_is_not_filled_with_full_trace(self) -> None:
        self.assertEqual(kev_parts.build_state("first_2", self.row, self.config), "Case facts")
        with self.assertRaises(KeyError):
            kev_parts.build_request("first_3", self.row, self.config)

    def test_text_cap_keeps_last_tokens(self) -> None:
        class Tokenizer:
            def encode(self, text: str, add_special_tokens: bool) -> SimpleNamespace:
                return SimpleNamespace(ids=list(text))

            def decode(self, tokens: list[str], skip_special_tokens: bool) -> str:
                return "".join(tokens)

        self.assertEqual(kev_parts.full_trace("12345", Tokenizer(), 3), "345")


class PairTests(unittest.TestCase):
    def test_only_readable_distinct_wrong_choices_with_strict_preference(self) -> None:
        config = {"option_letters": list("ABCD"), "bootstrap_draws": 100, "bootstrap_seed": 0, "confidence": 0.95}
        answers = np.array([["B", "A", "B", None, "C"], ["A", "C", "B", "D", None]], dtype=object)
        correct = answers == "C"
        preference = np.array([[0.7, 0.1, 0.7, 0, 0.2], [0.2, 0.6, 0.1, 0.1, 0]])
        full = np.array([[1, 0, 1, 0, 1], [1, 4, 3, 2, 0]])
        shorter = -preference
        results = evaluate_kev_parts.wrong_choices(correct, answers, preference, full, shorter, config)
        self.assertEqual(results["pairs"], 4)
        self.assertEqual(results["tied_preferences_excluded"], 1)
        agreement = results["agreement_with_kev_4b"]
        self.assertEqual(agreement["kev-4b"]["questions"], 2)
        self.assertEqual(agreement["kev-4b"]["estimate"], 0.5)
        self.assertEqual(agreement["kev-4b_minus_shorter"]["estimate"], 0.5)

    def test_question_mean_and_half_credit_for_ties(self) -> None:
        scores = np.array([[1, 1, 0], [1, 2, 0]])
        pairs = np.zeros((2, 3, 3), dtype=bool)
        pairs[:, 0, 1] = True
        pairs[0, 0, 2] = True
        np.testing.assert_equal(evaluate_kev_parts.pair_agreement(scores, pairs), [0.75, 0.0])
