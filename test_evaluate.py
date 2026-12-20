import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import evaluate


CONFIG = {"bootstrap_draws": 1000, "bootstrap_seed": 0, "confidence": 0.95}


def answers(letters: str, thinking: bool) -> list[dict]:
    prefix = "reasoning</think>\n" if thinking else ""
    return [
        {
            "gold": "A", "output": prefix + "Answer: " + letter, "finish_reason": "stop", "output_tokens": 1,
            "question_index": index // 5, "answer_logprobs": [-0.1, -2.4],
        }
        for index, letter in enumerate(letters)
    ]


class ThinkingTests(unittest.TestCase):
    def test_gains_losses_consistency_and_rank_of_the_correct_option(self) -> None:
        on = answers("AAAAB" "BBBBB" "AABB?" "AAABB", True)
        off = answers("ABBBB" "AAAAA" "AABBB" "ABBBB", False)
        for row in off[10:15]:
            row["answer_logprobs"] = [-2.4, -0.1]
        run = {"question_count": 4, "samples_per_question": 5, "option_letters": ["A", "B"]}
        result = evaluate.thinking_comparison(on, off, run, CONFIG)
        self.assertEqual((result["gained"]["estimate"], result["lost"]["estimate"]), (0.25, 0.25))
        self.assertEqual(result["same_answer_difference"]["estimate"], 0.0)
        self.assertEqual(result["thinking"]["same_answer_share"]["estimate"], 0.25)
        self.assertEqual(result["no_thinking"]["mixed_share"]["estimate"], 0.75)
        first, second = result["by_rank_without_thinking"]
        self.assertEqual((first["questions"], second["questions"]), (3, 1))
        self.assertAlmostEqual(first["no_thinking"]["estimate"], 7 / 15)
        self.assertAlmostEqual(first["thinking"]["estimate"], 7 / 15)
        self.assertEqual((second["no_thinking"]["estimate"], second["thinking"]["estimate"]), (0.4, 0.4))

    def test_rank_uses_the_answer_token_and_needs_option_probabilities(self) -> None:
        row = {"option_logprobs": [[-5.0, -6.0], [-0.2, -1.9], [-9.0, -9.0]]}
        self.assertEqual(evaluate.answer_logprobs(row), [-0.2, -1.9])
        self.assertIsNone(evaluate.answer_logprobs({"option_logprobs": []}))
        off = answers("AAAAA", False)
        for row in off:
            row["answer_logprobs"] = None
        run = {"samples_per_question": 5, "option_letters": ["A", "B"]}
        with self.assertRaisesRegex(ValueError, "No option probabilities"):
            evaluate.gold_ranks(off, run)

    def test_paired_accuracy_and_question_counts(self) -> None:
        on = answers("AAAAB" "BBBBB" "AABB?" "AAABB", True)
        off = answers("ABBBB" "AAAAA" "AABBB" "ABBBB", False)
        on[9]["finish_reason"] = "length"
        on[9]["output_tokens"] = 41
        run = {"question_count": 4, "samples_per_question": 5, "option_letters": ["A", "B"]}
        result = evaluate.thinking_comparison(on, off, run, CONFIG)
        self.assertEqual(result["thinking"]["accuracy"]["estimate"], 9 / 20)
        self.assertEqual(result["thinking"]["parsed_accuracy"]["estimate"], 9 / 18)
        self.assertEqual(result["thinking"]["unparsed"], 2)
        self.assertEqual(result["thinking"]["truncated"], 1)
        self.assertEqual(result["thinking"]["mean_output_tokens"], 3)
        self.assertEqual(result["no_thinking"]["mean_output_tokens"], 1)
        self.assertEqual(result["no_thinking"]["accuracy"]["estimate"], 9 / 20)
        self.assertEqual(result["difference"]["estimate"], 0)
        self.assertEqual(result["better"], 2)
        self.assertEqual(result["worse"], 1)
        self.assertEqual(result["same"], 1)
        self.assertEqual(result["better_by_at_least_three"], 1)
        self.assertEqual(result["worse_by_at_least_three"], 1)

    def test_consistency_counts(self) -> None:
        on = answers("AAAAA" "ABBBB" "BBBBB" "BBBB?" "AAAAA" "AAAAB" "?????" "AAABB" "AABBB", True)
        off = answers("BBBBB" "BBBBB" "BBBBB" "BBBBB" "AAAAA" "AAAAA" "AAAAA" "AABBB" "AAABB", False)
        run = {"question_count": 9, "samples_per_question": 5, "option_letters": ["A", "B"]}
        result = evaluate.thinking_comparison(on, off, run, CONFIG)
        self.assertEqual(result["thinking"]["same_answer"], 3)
        self.assertEqual(result["no_thinking"]["same_answer"], 7)
        self.assertEqual(result["thinking"]["questions_by_correct_answers"], [3, 1, 1, 1, 1, 2])
        self.assertEqual(result["no_thinking"]["questions_by_correct_answers"], [4, 0, 1, 1, 0, 3])
        self.assertEqual(result["thinking"]["mixed"], 4)
        self.assertEqual(result["no_thinking"]["mixed"], 2)
        self.assertEqual(result["thinking"]["any_right"], 6)
        self.assertEqual(result["no_thinking"]["any_right"], 5)
        self.assertEqual(result["all_wrong_to_some_right"], 2)
        self.assertEqual(result["all_right_to_some_wrong"], 2)

    def test_question_counts_include_empty_groups(self) -> None:
        run = {"question_count": 1, "samples_per_question": 5, "option_letters": ["A", "B"]}
        result = evaluate.thinking_comparison(answers("BBBBB", True), answers("BBBBB", False), run, CONFIG)
        self.assertEqual(result["thinking"]["questions_by_correct_answers"], [1, 0, 0, 0, 0, 0])

    def test_constant_paired_gain_has_zero_width_interval(self) -> None:
        on = answers("AAAAA" "ABBBB", True)
        off = answers("AAAAB" "BBBBB", False)
        run = {"question_count": 2, "samples_per_question": 5, "option_letters": ["A", "B"]}
        result = evaluate.thinking_comparison(on, off, run, CONFIG)
        np.testing.assert_allclose(result["difference"]["interval"], [0.2, 0.2])


class ReaderTests(unittest.TestCase):
    def test_mixed_questions_have_equal_weight_and_ties_share_credit(self) -> None:
        correct = np.array([
            [1, 0, 0, 0, 0],
            [1, 1, 0, 0, 0],
            [1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0],
        ], dtype=bool)
        scores = [[3, 3, 2, 1, 0], [1, 1, 2, 2, 2], [4] * 5, [-1] * 5]
        draws = np.array([[0, 1, 2, 3], [0, 0, 1, 3], [2, 2, 3, 3], [3, 3, 3, 3]])
        with patch.object(evaluate, "question_draws", return_value=draws):
            result = evaluate.reader_comparison(correct, {"test": scores}, {}, CONFIG)
        self.assertEqual(result["questions"], 4)
        self.assertEqual(result["mixed"], 2)
        self.assertEqual(result["all_right"], 1)
        self.assertEqual(result["all_wrong"], 1)
        self.assertEqual(result["random"]["estimate"], 8 / 20)
        self.assertEqual(result["perfect"]["estimate"], 3 / 4)
        self.assertEqual(result["differences"], [])
        method = result["methods"]["test"]
        self.assertEqual(method["within_auroc"]["estimate"], (3.5 / 4 + 0) / 2)
        self.assertEqual(method["within_auroc"]["interval"], [7 / 12, 7 / 12])
        self.assertEqual(method["within_auroc"]["undefined_draws"], 2)
        self.assertAlmostEqual(method["overall_auroc"]["estimate"], (60 + 11.5 + 13) / 96)
        self.assertEqual(method["overall_auroc"]["undefined_draws"], 1)
        self.assertEqual(method["best_of_five"]["estimate"], (0.5 + 0 + 1 + 0) / 4)

    def test_each_kev_pair_once_with_method_minus_reference(self) -> None:
        correct = np.array([[1, 0, 0, 0, 0]], dtype=bool)
        good = [1, 0, 0, 0, 0]
        bad = [0, 1, 1, 1, 1]
        kev = {"random": bad, "untrained": bad, "mixed": good}
        result = evaluate.reader_comparison(correct, {"baseline": bad}, kev, CONFIG | {"bootstrap_draws": 2})
        differences = result["differences"]
        self.assertCountEqual(
            [(row["method"], row["reference"]) for row in differences],
            [
                ("random", "baseline"), ("untrained", "baseline"), ("mixed", "baseline"),
                ("random", "untrained"), ("mixed", "untrained"), ("mixed", "random"),
            ],
        )
        for row in differences:
            expected = 1 if row["method"] == "mixed" else 0
            for metric in ("within_auroc", "overall_auroc", "best_of_five"):
                self.assertEqual(row[metric]["estimate"], expected)
                self.assertEqual(row[metric]["interval"], [expected, expected])

    def test_differences_use_the_same_resampled_questions(self) -> None:
        correct = np.array([[1, 0, 0, 0, 0]] * 2, dtype=bool)
        good = [1, 0, 0, 0, 0]
        bad = [0, 1, 1, 1, 1]
        baseline = {"reference": good + bad}
        kev = {"untrained": bad + good, "tuned": good + bad}
        draws = np.array([[0, 1], [0, 0], [1, 1]])
        with patch.object(evaluate, "question_draws", return_value=draws) as sample:
            result = evaluate.reader_comparison(correct, baseline, kev, CONFIG)
        sample.assert_called_once()
        differences = {(row["method"], row["reference"]): row for row in result["differences"]}
        self.assertEqual(len(differences), 3)
        for metric in ("within_auroc", "overall_auroc", "best_of_five"):
            identical = differences["tuned", "reference"][metric]
            self.assertEqual(identical["interval"], [0, 0])
            opposite = differences["tuned", "untrained"][metric]
            self.assertEqual(opposite["estimate"], 0)
            np.testing.assert_allclose(opposite["interval"], [-0.95, 0.95])


class SettingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.correct = np.array([
            [1, 0, 0, 1, 0],
            [1, 1, 0, 0, 0],
            [0, 0, 1, 1, 1],
            [1, 0, 1, 0, 0],
        ], dtype=bool)
        self.runs = [
            [5, 1, 2, 4, 3] + [2, 5, 1, 3, 4] + [1, 2, 5, 4, 3] + [4, 3, 1, 5, 2],
            [1, 2, 3, 4, 5] + [5, 4, 3, 2, 1] + [3, 1, 4, 5, 2] + [2, 5, 4, 1, 3],
            [3, 5, 1, 2, 4] + [4, 1, 5, 2, 3] + [5, 4, 3, 2, 1] + [1, 2, 3, 5, 4],
        ]
        self.config = CONFIG | {"bootstrap_draws": 50}

    def test_three_identical_runs_give_the_result_of_one(self) -> None:
        one = evaluate.reader_comparison(self.correct, {}, {"single": self.runs[0]}, self.config)
        three = evaluate.reader_comparison(self.correct, {}, {"setting": [self.runs[0]] * 3}, self.config)
        for metric in ("within_auroc", "overall_auroc", "best_of_five"):
            single = one["methods"]["single"][metric]
            setting = three["methods"]["setting"][metric]
            self.assertNotIn("runs", single)
            self.assertAlmostEqual(setting["estimate"], single["estimate"])
            np.testing.assert_allclose(setting["interval"], single["interval"])
            self.assertEqual(setting["undefined_draws"], single["undefined_draws"])
            self.assertEqual(setting["runs"], [single["estimate"]] * 3)

    def test_the_mean_is_the_average_of_the_run_estimates(self) -> None:
        result = evaluate.reader_comparison(self.correct, {}, {"setting": self.runs}, self.config)
        for metric in ("within_auroc", "overall_auroc", "best_of_five"):
            setting = result["methods"]["setting"][metric]
            for run, scores in zip(setting["runs"], self.runs, strict=True):
                alone = evaluate.reader_comparison(self.correct, {}, {"run": scores}, self.config)
                self.assertAlmostEqual(run, alone["methods"]["run"][metric]["estimate"])
            self.assertAlmostEqual(setting["estimate"], sum(setting["runs"]) / 3)
            self.assertNotEqual(len(set(setting["runs"])), 1)

    def test_differences_take_the_run_mean_within_each_draw(self) -> None:
        draws = np.array([[0, 1, 2, 3], [0, 0, 1, 1], [2, 3, 3, 0], [1, 2, 1, 2]])
        reference = [3, 3, 3, 3, 3] * 4
        with patch.object(evaluate, "question_draws", return_value=draws):
            result = evaluate.reader_comparison(
                self.correct, {"constant": reference}, {"untrained": self.runs[1], "setting": self.runs}, CONFIG
            )
        per_run = []
        for scores in self.runs:
            per_run.append(evaluate.reader_scores(self.correct, np.array(scores).reshape(4, 5), draws))
        untrained = per_run[1]
        constant = evaluate.reader_scores(self.correct, np.array(reference).reshape(4, 5), draws)
        differences = {(row["method"], row["reference"]): row for row in result["differences"]}
        for metric in ("within_auroc", "overall_auroc", "best_of_five"):
            mean = (per_run[0][metric] + per_run[1][metric] + per_run[2][metric]) / 3
            for other, values in [("untrained", untrained), ("constant", constant)]:
                paired = mean - values[metric]
                difference = differences["setting", other][metric]
                self.assertAlmostEqual(difference["estimate"], paired[0])
                np.testing.assert_allclose(difference["interval"], np.quantile(paired[1:], [0.025, 0.975]))


class KevAnswerFileTests(unittest.TestCase):
    def setUp(self) -> None:
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "answers.jsonl"
        self.records = [
            {"question_index": 3, "output": "x</think>\nAnswer: B", "finish_reason": "stop"},
            {"question_index": 3, "output": "x</think>\nAnswer: A", "finish_reason": "stop"},
            {"question_index": 3, "output": "x", "finish_reason": "length"},
        ]

    def read(self, rows: list[dict]) -> list[float]:
        self.path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return evaluate.read_kev_answers(self.path, self.records, ["A", "B"])

    def test_score_is_the_probability_of_the_chosen_option(self) -> None:
        row = {"question_index": 3, "probabilities": {"A": 0.25, "B": 0.75}}
        self.assertEqual(self.read([row]), [0.75, 0.25, 0.0])

    def test_missing_duplicate_or_incomplete_answers_fail(self) -> None:
        row = {"question_index": 3, "probabilities": {"A": 0.25, "B": 0.75}}
        for rows in [[], [row, row], [row | {"probabilities": {"A": 1.0}}], [{"question_index": 3}]]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.read(rows)


class KevFileTests(unittest.TestCase):
    def setUp(self) -> None:
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "kev.jsonl"
        self.first = {"question_index": 1, "sample_index": 0, "score": -2}
        self.second = {"question_index": 1, "sample_index": 1, "score": 0.75}

    def read(self, rows: list[dict]) -> list[float]:
        self.path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return evaluate.read_kev_scores(self.path, [self.first, self.second])

    def test_order_does_not_matter(self) -> None:
        self.assertEqual(self.read([self.second, self.first]), [-2, 0.75])

    def test_missing_duplicate_unexpected_or_invalid_scores_fail(self) -> None:
        extra = self.first | {"question_index": 2}
        for rows in [
            [self.first], [self.first, self.first, self.second], [self.first, self.second, extra],
            [self.first, extra], [self.first, {}], [self.first, self.second | {"sample_index": True}],
        ]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.read(rows)
        for score in [float("inf"), float("-inf"), float("nan"), True, None, "1"]:
            with self.subTest(score=score), self.assertRaises(ValueError):
                self.read([self.first, self.second | {"score": score}])


class ValidationTests(unittest.TestCase):
    def test_rejects_test_runs_before_download(self) -> None:
        with patch.object(evaluate.traces, "read_chunks") as read:
            with self.assertRaises(ValueError):
                evaluate.read_medqa({"thinking_run": "metamedqa"}, True, set())
            read.assert_not_called()

    def test_validation_split_removes_overlap_from_both_sides(self) -> None:
        questions = ["a b c d e", "f g h i j", "k l m n o", "a b c d e"]
        config = {
            "metamedqa_dataset": "synthetic", "metamedqa_split": "test",
            "metamedqa_revision": "abc", "validation_share": 0.5, "split_seed": 0, "overlap_cutoff": 0.30,
        }
        with (
            patch.object(evaluate, "load_dataset", return_value={"question": ["k l m n o"]}) as load,
            patch.object(evaluate.split, "split_questions", return_value=([0, 1], [2, 3])),
        ):
            training, validation, counts = evaluate.validation_split(questions, config)
        load.assert_called_once_with("synthetic", revision="abc", split="test")
        self.assertEqual(training, {1})
        self.assertEqual(validation, {3})
        self.assertEqual(counts["removed_training"], 1)
        self.assertEqual(counts["removed_validation"], 1)

    def test_rejects_wrong_thinking_mode(self) -> None:
        config = {"thinking_run": "medqa-train", "trace_dataset": "synthetic", "trace_revision": "abc"}
        run = {"enable_thinking": False, "samples_per_question": 5}
        with patch.object(evaluate.traces, "read_chunks", return_value=(run, [])):
            with self.assertRaisesRegex(ValueError, "Unexpected thinking mode"):
                evaluate.read_medqa(config, True, set())


class PairedRunTests(unittest.TestCase):
    def setUp(self) -> None:
        def run(thinking: bool) -> tuple[dict, list]:
            settings = {
                "question_count": 3,
                "samples_per_question": 5,
                "option_letters": ["A", "B"],
                "enable_thinking": thinking,
            }
            chunk = answers("AABBB" * 3, thinking)
            for index, row in enumerate(chunk):
                row.update(
                    question_index=index // 5, sample_index=index % 5,
                    question=str(index // 5), options={},
                    output_token_ids=[1], output_logprobs=[-1.0], option_logprobs=[[-0.1, -2.4]],
                )
            return settings, [chunk[::-1]]

        self.config = CONFIG | {
            "bootstrap_draws": 2, "kev_scores": {}, "kev_answers": {}, "sample_seed": 0, "tfidf": {"min_df": 2},
            "trace_dataset": "synthetic", "trace_revision": "abc", "thinking_run": "medqa-train",
            "no_thinking_run": "medqa-train-no-thinking", "evaluated_questions": "validation",
        }
        self.thinking_run = run(True)
        runs = [run(False), self.thinking_run]
        self.enterContext(patch.object(evaluate.traces, "read_chunks", side_effect=runs))
        self.enterContext(patch.object(evaluate, "validation_split", return_value=({2}, {0}, {})))
        self.fit = self.enterContext(patch.object(evaluate.baselines, "length_and_hedge_scores", return_value=[0.5] * 5))
        self.tfidf = self.enterContext(patch.object(evaluate.baselines, "tfidf_scores", return_value=[0.5] * 5))

    def test_rejects_different_questions_at_the_same_index(self) -> None:
        _, chunks = self.thinking_run
        for row in chunks[0]:
            if row["question_index"] == 0:
                row["question"] = "A different question"
        with self.assertRaisesRegex(ValueError, "Mismatched MedQA runs"):
            evaluate.evaluate(self.config)

    def test_fit_and_score_use_only_the_retained_questions(self) -> None:
        results = evaluate.evaluate(self.config)
        self.fit.assert_called_once()
        training, labels, validation = self.fit.call_args.args
        self.assertEqual([row["question_index"] for row in training], [2] * 5)
        self.assertEqual(labels, [True, True, False, False, False])
        self.assertEqual([row["question_index"] for row in validation], [0] * 5)
        self.assertEqual(results["thinking"]["questions"], 3)
        self.assertEqual(results["validation"]["questions"], 1)

    def test_tfidf_is_fitted_on_the_sample_and_on_the_mixed_questions(self) -> None:
        _, chunks = self.thinking_run
        for row in chunks[0]:
            if row["question_index"] == 1:
                row["output"] = "reasoning</think>\nAnswer: A"
        with (
            patch.object(evaluate, "validation_split", return_value=({1, 2}, {0}, {})),
            patch.object(evaluate.split, "sample_questions", return_value={1}) as sample,
        ):
            results = evaluate.evaluate(self.config)
        sample.assert_called_once_with({1, 2}, 1, 0)
        self.assertEqual(self.tfidf.call_count, 2)
        random_call, mixed_call = self.tfidf.call_args_list
        training, labels, validation, settings = random_call.args
        self.assertEqual([row["question_index"] for row in training], [1] * 5)
        self.assertEqual(labels, [True] * 5)
        self.assertEqual([row["question_index"] for row in validation], [0] * 5)
        self.assertEqual(settings, {"min_df": 2})
        training, labels, validation, settings = mixed_call.args
        self.assertEqual([row["question_index"] for row in training], [2] * 5)
        self.assertEqual(labels, [True, True, False, False, False])
        self.assertEqual([row["question_index"] for row in validation], [0] * 5)
        self.assertEqual(settings, {"min_df": 2})
        self.assertIn("tfidf_random", results["validation"]["methods"])
        self.assertIn("tfidf_mixed", results["validation"]["methods"])

    def test_a_setting_reads_every_run(self) -> None:
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        paths = []
        for run in range(2):
            path = folder / f"run{run}.jsonl"
            rows = [{"question_index": 0, "sample_index": sample, "score": run + sample} for sample in range(5)]
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            paths.append(str(path))
        config = self.config | {"kev_scores": {"untrained": paths[0], "setting": paths}}
        results = evaluate.evaluate(config)
        methods = results["validation"]["methods"]
        self.assertNotIn("runs", methods["untrained"]["best_of_five"])
        self.assertEqual(methods["setting"]["best_of_five"]["runs"], [0, 0])

    def test_a_repeated_run_fails(self) -> None:
        with self.assertRaisesRegex(ValueError, "Repeated score file"):
            evaluate.evaluate(self.config | {"kev_scores": {"setting": ["run.jsonl", "run.jsonl"]}})

    def test_an_empty_setting_fails(self) -> None:
        with self.assertRaisesRegex(ValueError, "No score files"):
            evaluate.evaluate(self.config | {"kev_scores": {"setting": []}})


def trace_run(outputs: str, golds: str, thinking: bool) -> tuple[dict, list[list[dict]]]:
    settings = {
        "question_count": len(golds),
        "samples_per_question": 5,
        "option_letters": ["A", "B"],
        "enable_thinking": thinking,
    }
    chunk = answers(outputs, thinking)
    for index, row in enumerate(chunk):
        row.update(
            question_index=index // 5, sample_index=index % 5,
            question=str(index // 5), options={}, gold=golds[index // 5],
            output_token_ids=[1], output_logprobs=[-1.0 - index], option_logprobs=[[-0.1, -2.4]],
        )
    return settings, [chunk[::-1]]


class TestQuestionTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        kev_path = folder / "untrained.jsonl"
        rows = []
        for question in (0, 2):
            for sample in range(5):
                rows.append({"question_index": question, "sample_index": sample, "score": sample})
        kev_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        self.config = CONFIG | {
            "bootstrap_draws": 2, "kev_scores": {"untrained": str(kev_path)}, "kev_answers": {}, "sample_seed": 0, "tfidf": {"min_df": 2},
            "trace_dataset": "synthetic", "trace_revision": "abc", "thinking_run": "medqa-train",
            "no_thinking_run": "medqa-train-no-thinking", "evaluated_questions": "test",
            "test_run": "metamedqa", "test_no_thinking_run": "metamedqa-no-thinking",
        }
        self.test_on = trace_run("AAAAB" "AAAAA" "BBAAA", "AEB", True)
        runs = [
            trace_run("AABBB" * 3, "AAA", False),
            trace_run("AABBB" * 3, "AAA", True),
            trace_run("AABBB" "BBBBB" "BBBBB", "AEB", False),
            self.test_on,
        ]
        self.read = self.enterContext(patch.object(evaluate.traces, "read_chunks", side_effect=runs))
        self.enterContext(patch.object(evaluate, "validation_split", return_value=({1, 2}, {0}, {})))

        def constant(
            training: list[dict], training_labels: list[bool], records: list[dict], *tfidf: dict
        ) -> list[float]:
            return [0.5] * len(records)

        self.fit = self.enterContext(patch.object(evaluate.baselines, "length_and_hedge_scores", side_effect=constant))
        self.tfidf = self.enterContext(patch.object(evaluate.baselines, "tfidf_scores", side_effect=constant))

    def test_readers_and_thinking_use_the_test_questions_with_a_correct_option(self) -> None:
        results = evaluate.evaluate(self.config)
        names = [call.args[2] for call in self.read.call_args_list]
        self.assertEqual(names, ["medqa-train-no-thinking", "medqa-train", "metamedqa-no-thinking", "metamedqa"])
        self.assertNotIn("validation", results)
        self.assertEqual(results["split"], {"test": 2, "test_without_correct_option": 1})
        self.assertEqual(results["test"]["questions"], 2)
        self.assertEqual(results["test"]["mixed"], 2)
        self.assertIn("untrained", results["test"]["methods"])
        thinking = results["thinking"]
        self.assertEqual(thinking["questions"], 2)
        self.assertEqual(thinking["thinking"]["accuracy"]["estimate"], 6 / 10)
        self.assertEqual(thinking["no_thinking"]["accuracy"]["estimate"], 7 / 10)
        self.assertEqual(thinking["better"], 1)
        self.assertEqual(thinking["worse_by_at_least_three"], 1)

    def test_baselines_are_fitted_on_the_training_questions_and_score_the_test_traces(self) -> None:
        evaluate.evaluate(self.config)
        training, training_labels, records = self.fit.call_args.args
        self.assertEqual([row["question_index"] for row in training], [1] * 5 + [2] * 5)
        self.assertEqual([row["question_index"] for row in records], [0] * 5 + [2] * 5)
        expected_logprobs = [-1.0, -2.0, -3.0, -4.0, -5.0, -11.0, -12.0, -13.0, -14.0, -15.0]
        self.assertEqual([row["mean_logprob"] for row in records], expected_logprobs)
        self.assertEqual(self.tfidf.call_count, 2)
        for call in self.tfidf.call_args_list:
            self.assertEqual([row["question_index"] for row in call.args[2]], [0] * 5 + [2] * 5)

    def test_rejects_different_test_questions_at_the_same_index(self) -> None:
        _, chunks = self.test_on
        for row in chunks[0]:
            if row["question_index"] == 2:
                row["question"] = "A different question"
        with self.assertRaisesRegex(ValueError, "Mismatched MetaMedQA runs"):
            evaluate.evaluate(self.config)

    def test_rejects_a_different_answer_key_for_a_question_left_out(self) -> None:
        _, chunks = self.test_on
        for row in chunks[0]:
            if row["question_index"] == 1:
                row["gold"] = "C"
        with self.assertRaisesRegex(ValueError, "Mismatched MetaMedQA runs"):
            evaluate.evaluate(self.config)


class ConfigTests(unittest.TestCase):
    def test_step_and_split_settings_are_joined_and_both_files_returned(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            split_path = Path(folder) / "split.toml"
            split_path.write_text("split_seed = 0\n", encoding="utf-8")
            step_path = Path(folder) / "step.toml"
            step_path.write_text(f'split_config = "{split_path.as_posix()}"\nconfidence = 0.95\n', encoding="utf-8")
            config, files = evaluate.read_config(step_path)
        self.assertEqual(config["split_seed"], 0)
        self.assertEqual(config["confidence"], 0.95)
        self.assertEqual(sorted(files), ["split.toml", "step.toml"])

    def test_a_setting_in_both_files_fails(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            split_path = Path(folder) / "split.toml"
            split_path.write_text("split_seed = 0\n", encoding="utf-8")
            step_path = Path(folder) / "step.toml"
            step_path.write_text(f'split_config = "{split_path.as_posix()}"\nsplit_seed = 1\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Settings in both config files"):
                evaluate.read_config(step_path)
