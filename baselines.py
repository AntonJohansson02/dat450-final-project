import re
import statistics

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import labels

HEDGE_WORDS = ["maybe", "perhaps", "possibly", "considering", "however", "or"]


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


def thinking_text(record: dict) -> str:
    return record["output"].split("</think>")[0].replace("<think>", "")


def length_and_hedge_features(record: dict) -> list[float]:
    words = re.findall(r"\w+", thinking_text(record).lower())
    hedge_count = 0
    for word in words:
        if word in HEDGE_WORDS:
            hedge_count += 1
    return [float(record["output_tokens"]), float(hedge_count)]


def length_and_hedge_scores(
    training_records: list[dict],
    training_labels: list[bool],
    records: list[dict],
) -> list[float]:
    training_features = []
    for record in training_records:
        training_features.append(length_and_hedge_features(record))
    features = []
    for record in records:
        features.append(length_and_hedge_features(record))
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=1000),
    )
    model.fit(training_features, training_labels)
    return model.predict_proba(features)[:, 1].tolist()


def tfidf_scores(
    training_records: list[dict],
    training_labels: list[bool],
    records: list[dict],
    settings: dict,
) -> list[float]:
    training_texts = []
    for record in training_records:
        training_texts.append(thinking_text(record))
    texts = []
    for record in records:
        texts.append(thinking_text(record))
    vectorizer = TfidfVectorizer(
        lowercase=settings["lowercase"],
        token_pattern=settings["token_pattern"],
        ngram_range=tuple(settings["ngram_range"]),
        min_df=settings["min_df"],
        sublinear_tf=settings["sublinear_tf"],
        norm=settings["norm"],
    )
    classifier = LogisticRegression(C=settings["C"], max_iter=settings["max_iter"])
    model = make_pipeline(vectorizer, classifier)
    model.fit(training_texts, training_labels)
    return model.predict_proba(texts)[:, 1].tolist()
