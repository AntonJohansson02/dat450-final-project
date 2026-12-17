import random

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split

import labels


def split_questions(
    question_indices: list[int],
    validation_share: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    if len(set(question_indices)) != len(question_indices):
        raise ValueError("Duplicate question indices")
    ordered = sorted(question_indices)
    training, validation = train_test_split(
        ordered,
        test_size=validation_share,
        random_state=seed,
    )
    return training, validation


def remove_overlap(
    medqa_questions: list[str],
    metamedqa_questions: list[str],
    training: list[int],
    validation: list[int],
    cutoff: float,
) -> tuple[list[int], list[int]]:
    if not 0 < cutoff <= 1:
        raise ValueError("Overlap cutoff must be in (0, 1]")

    vectorizer = CountVectorizer(
        lowercase=True,
        token_pattern=r"\w+",
        ngram_range=(5, 5),
        binary=True,
    )
    grams = vectorizer.fit_transform(medqa_questions + metamedqa_questions)
    sizes = grams.count_nonzero(axis=1)
    test = list(range(len(medqa_questions), grams.shape[0]))

    def keep_distinct(indices: list[int], reference: list[int]) -> list[int]:
        # A dot product of binary rows counts shared 5-grams.
        shared = (grams[indices] @ grams[reference].T).tocoo()
        union = sizes[indices][shared.row] + sizes[reference][shared.col] - shared.data
        similarity = shared.data / union
        excluded = set(shared.row[similarity >= cutoff])
        return [index for row, index in enumerate(indices) if row not in excluded]

    kept_validation = keep_distinct(validation, test)
    kept_training = keep_distinct(training, test + kept_validation)
    return kept_training, kept_validation


def mixed_questions(records: list[dict], option_letters: list[str]) -> set[int]:
    right = set()
    wrong = set()
    for record in records:
        if labels.is_correct(record, option_letters, thinking=True):
            right.add(record["question_index"])
        else:
            wrong.add(record["question_index"])
    return right & wrong


def sample_questions(questions: set[int], count: int, seed: int) -> set[int]:
    return set(random.Random(seed).sample(sorted(questions), count))
