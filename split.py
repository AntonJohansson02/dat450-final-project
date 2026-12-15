from sklearn.model_selection import train_test_split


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
