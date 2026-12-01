"""SageMaker-packaged copy of the project's text model contract."""

import re
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

LABELS = [
    "healthy",
    "gaslighting",
    "guilt_tripping",
    "emotional_blackmail",
    "emotional_pressure",
    "blame_shifting",
]


def clean_text(text: str) -> str:
    """Validate text and collapse repeated whitespace like DataPreprocessor.clean."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Provide nonempty text.")
    return re.sub(r"\s+", " ", text).strip()


def build_model() -> Pipeline:
    """Build the same TF-IDF and balanced logistic-regression pipeline as the app."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=1,
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    C=1.0,
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )


def predict_text(model: Pipeline, text: str, threshold: float = 0.25) -> dict:
    """Return labels, class scores, and influential phrases for one message."""
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ValueError("threshold must be a number between 0 and 1.")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1.")

    clean = clean_text(text)
    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["classifier"]
    probabilities = model.predict_proba([clean])[0]
    best_index = int(np.argmax(probabilities))
    top_candidate = str(classifier.classes_[best_index])
    confidence = float(probabilities[best_index])

    sparse_row = vectorizer.transform([clean]).tocoo()
    weights = classifier.coef_[best_index]
    terms = vectorizer.get_feature_names_out()
    candidates = [
        (str(terms[column]), float(value * weights[column]))
        for column, value in zip(sparse_row.col, sparse_row.data)
        if value * weights[column] > 0
    ]
    candidates.sort(key=lambda item: item[1], reverse=True)

    return {
        "label": top_candidate if confidence >= threshold else "uncertain",
        "top_candidate": top_candidate,
        "confidence": round(confidence, 4),
        "scores": {
            str(label): round(float(score), 4)
            for label, score in zip(classifier.classes_, probabilities)
        },
        "influential_phrases": [
            {"phrase": phrase, "contribution": round(score, 4)}
            for phrase, score in candidates[:5]
        ],
        "notice": (
            "Pattern classification only; context and intent cannot be established "
            "from text alone. Not professional advice."
        ),
    }


def predict_batch(model: Pipeline, records: list[dict], threshold: float = 0.25) -> dict:
    """Classify up to 500 CSV records in one vectorized endpoint request."""
    if not records or len(records) > 500:
        raise ValueError("Provide between 1 and 500 records.")
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ValueError("threshold must be a number between 0 and 1.")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1.")

    texts = [clean_text(record.get("text")) for record in records]
    classifier = model.named_steps["classifier"]
    vectorizer = model.named_steps["tfidf"]
    probabilities = model.predict_proba(texts)
    feature_rows = vectorizer.transform(texts)
    terms = vectorizer.get_feature_names_out()
    predictions = []

    for row_index, (record, text, row_scores) in enumerate(
        zip(records, texts, probabilities), start=1
    ):
        class_index = int(np.argmax(row_scores))
        top_candidate = str(classifier.classes_[class_index])
        confidence = float(row_scores[class_index])
        sparse_row = feature_rows.getrow(row_index - 1).tocoo()
        weights = classifier.coef_[class_index]
        candidates = [
            (str(terms[column]), float(value * weights[column]))
            for column, value in zip(sparse_row.col, sparse_row.data)
            if value * weights[column] > 0
        ]
        candidates.sort(key=lambda item: item[1], reverse=True)

        prediction = {
            "row": row_index,
            "text": text,
            "label": top_candidate if confidence >= threshold else "uncertain",
            "top_candidate": top_candidate,
            "confidence": round(confidence, 4),
            "scores": {
                str(label): round(float(score), 4)
                for label, score in zip(classifier.classes_, row_scores)
            },
            "influential_phrases": [
                {"phrase": phrase, "contribution": round(score, 4)}
                for phrase, score in candidates[:5]
            ],
        }
        expected_label = record.get("expected_label")
        if expected_label:
            prediction["expected_label"] = expected_label
        predictions.append(prediction)

    label_counts = Counter(prediction["label"] for prediction in predictions)
    return {
        "total": len(predictions),
        "summary": dict(sorted(label_counts.items())),
        "predictions": predictions,
    }
