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
