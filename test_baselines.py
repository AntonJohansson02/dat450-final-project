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


class MeanLogprobTests(unittest.TestCase):
    def test_average_over_output_tokens(self) -> None:
        records = [
            {"output_logprobs": [-0.5, -1.5]},
            {"output_logprobs": [-0.25, -0.25, -0.25, -0.25]},
        ]
        scores = baselines.mean_logprob_scores(records)
        self.assertEqual(scores, [-1.0, -0.25])

    def test_empty_trace_fails(self) -> None:
        with self.assertRaises(ValueError):
            baselines.mean_logprob_scores([{"output_logprobs": []}])


def make_trace(output_tokens: int, thinking: str) -> dict:
    return {
        "output_tokens": output_tokens,
        "output": f"<think>{thinking}</think>\n\nAnswer: A",
    }


class LengthAndHedgeTests(unittest.TestCase):
    def test_features_count_tokens_and_hedge_words(self) -> None:
        record = make_trace(40, "Maybe B, or perhaps C. However, possibly D.")
        self.assertEqual(baselines.length_and_hedge_features(record), [40.0, 5.0])

    def test_hedge_words_are_whole_words_in_the_thinking_only(self) -> None:
        record = make_trace(12, "For this organ the answer is B.")
        record["output"] += "\nMaybe"
        self.assertEqual(baselines.length_and_hedge_features(record), [12.0, 0.0])

    def test_short_plain_traces_score_higher_when_they_are_right(self) -> None:
        short = make_trace(100, "It is B.")
        long = make_trace(900, "Maybe B, or perhaps C. However, possibly D.")
        training = [short, short, short, long, long, long]
        training_labels = [True, True, True, False, False, False]
        scores = baselines.length_and_hedge_scores(training, training_labels, [short, long])
        self.assertGreater(scores[0], 0.5)
        self.assertLess(scores[1], 0.5)


TFIDF = {
    "lowercase": True,
    "token_pattern": r"(?u)\b\w\w+\b",
    "ngram_range": [1, 2],
    "min_df": 2,
    "sublinear_tf": True,
    "norm": "l2",
    "C": 1.0,
    "max_iter": 2000,
}


class TfidfTests(unittest.TestCase):
    def test_words_seen_with_right_answers_score_higher(self) -> None:
        sure = make_trace(10, "The finding is classic, so it is B.")
        unsure = make_trace(10, "The finding is unclear, so it could be C.")
        training = [sure, sure, sure, unsure, unsure, unsure]
        training_labels = [True, True, True, False, False, False]
        scores = baselines.tfidf_scores(training, training_labels, [sure, unsure], TFIDF)
        self.assertGreater(scores[0], 0.5)
        self.assertLess(scores[1], 0.5)

    def test_only_the_thinking_text_is_read(self) -> None:
        sure = make_trace(10, "The finding is classic, so it is B.")
        unsure = make_trace(10, "The finding is unclear, so it could be C.")
        training = [sure, sure, sure, unsure, unsure, unsure]
        training_labels = [True, True, True, False, False, False]
        changed = make_trace(10, "The finding is classic, so it is B.")
        changed["output"] += " unclear could"
        scores = baselines.tfidf_scores(training, training_labels, [sure, changed], TFIDF)
        self.assertEqual(scores[0], scores[1])
