import unittest

import split


class SplitTests(unittest.TestCase):
    def test_every_question_on_exactly_one_side(self) -> None:
        training, validation = split.split_questions(list(range(10)), 0.2, 0)
        self.assertEqual(sorted(training + validation), list(range(10)))
        self.assertFalse(set(training) & set(validation))

    def test_validation_size(self) -> None:
        training, validation = split.split_questions(list(range(10)), 0.2, 0)
        self.assertEqual(len(validation), 2)
        self.assertEqual(len(training), 8)

    def test_same_seed_same_split_in_any_order(self) -> None:
        indices = list(range(10))
        first = split.split_questions(indices, 0.2, 3)
        second = split.split_questions(list(reversed(indices)), 0.2, 3)
        self.assertEqual(first, second)

    def test_duplicate_indices_fail(self) -> None:
        with self.assertRaises(ValueError):
            split.split_questions([0, 1, 1, 2], 0.2, 0)


class OverlapTests(unittest.TestCase):
    def test_removed_validation_question_cannot_exclude_training(self) -> None:
        questions = ["a b c d e", "a b c d e f"]
        test = ["b c d e f"]
        training, validation = split.remove_overlap(questions, test, [0], [1], 0.5)
        self.assertEqual(training, [0])
        self.assertEqual(validation, [])

    def test_exact_cutoff_excludes_question(self) -> None:
        # Three shared 5-grams out of ten distinct 5-grams.
        questions = ["a b c d e f g h i j", "a b c d e f g h i j k"]
        test = ["d e f g h i j l m n o"]
        training, validation = split.remove_overlap(questions, test, [1, 0], [], 0.30)
        self.assertEqual(training, [1])
        self.assertEqual(validation, [])

    def test_repeated_five_gram_counts_once(self) -> None:
        questions = ["a b c d e a b c d e"]
        training, _ = split.remove_overlap(questions, ["a b c d e"], [0], [], 0.5)
        self.assertEqual(training, [0])

    def test_ignores_case_and_punctuation(self) -> None:
        questions = ["A b, c d e", "a b c d e", "f g h i j"]
        training, validation = split.remove_overlap(questions, ["f g h i j"], [0, 2], [1], 1.0)
        self.assertEqual(training, [])
        self.assertEqual(validation, [1])

    def test_keeps_split_order_and_original_indices(self) -> None:
        questions = ["a b c d e", "b c d e f", "c d e f g", "d e f g h"]
        training = [3, 0, 2]
        validation = [1]
        kept = split.remove_overlap(questions, ["a b c d e"], training, validation, 1.0)
        self.assertEqual(kept, ([3, 2], [1]))
        self.assertEqual(training, [3, 0, 2])
        self.assertEqual(validation, [1])

    def test_invalid_cutoff_fails(self) -> None:
        for cutoff in [0, 1.1]:
            with self.assertRaises(ValueError):
                split.remove_overlap(["a b c d e"], ["f g h i j"], [0], [], cutoff)


LETTERS = ["A", "B", "C", "D"]


def make_record(question_index: int, sample_index: int, output: str, gold: str) -> dict:
    return {
        "question_index": question_index,
        "sample_index": sample_index,
        "finish_reason": "stop",
        "output": output,
        "gold": gold,
    }


class QuestionSetTests(unittest.TestCase):
    def test_mixed_questions_have_right_and_wrong_traces(self) -> None:
        records = [
            make_record(0, 0, "<think>x</think>Answer: A", "A"),
            make_record(0, 1, "<think>x</think>Answer: A", "A"),
            make_record(1, 0, "<think>x</think>Answer: A", "A"),
            make_record(1, 1, "<think>x</think>Answer: C", "A"),
            make_record(2, 0, "<think>x</think>Answer: D", "A"),
            make_record(2, 1, "<think>x</think>Answer: C", "A"),
        ]
        self.assertEqual(split.mixed_questions(records, LETTERS), {1})

    def test_sample_has_the_asked_size_and_repeats_with_the_seed(self) -> None:
        questions = set(range(100))
        first = split.sample_questions(questions, 30, 0)
        second = split.sample_questions(questions, 30, 0)
        self.assertEqual(len(first), 30)
        self.assertTrue(first <= questions)
        self.assertEqual(first, second)
        self.assertNotEqual(first, split.sample_questions(questions, 30, 1))
