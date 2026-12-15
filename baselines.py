import statistics

import labels


def agreement_scores(
    records: list[dict],
    option_letters: list[str],
    thinking: bool,
    samples_per_question: int,
) -> list[float]:
    answers = []
    answers_by_question = {}
    for record in records:
        answer = labels.parse_answer(record, option_letters, thinking)
        answers.append(answer)
        answers_by_question.setdefault(record["question_index"], []).append(answer)
    for question_answers in answers_by_question.values():
        if len(question_answers) != samples_per_question:
            raise ValueError("Question without the expected number of samples")
    scores = []
    for record, answer in zip(records, answers):
        if answer is None:
            scores.append(0.0)
            continue
        question_answers = answers_by_question[record["question_index"]]
        scores.append(question_answers.count(answer) / samples_per_question)
    return scores


def mean_logprob_scores(records: list[dict]) -> list[float]:
    scores = []
    for record in records:
        if not record["output_logprobs"]:
            raise ValueError("Trace without output tokens")
        scores.append(statistics.mean(record["output_logprobs"]))
    return scores
