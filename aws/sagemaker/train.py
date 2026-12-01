"""Train the existing communication-pattern classifier from a SageMaker S3 channel.

Supported input objects are CSV, JSON, and JSON Lines files containing records
with ``text`` and ``label`` fields. Training data is supplied through the
SageMaker ``training`` channel, normally populated from the S3 ``raw/`` prefix.
"""

import argparse
import csv
import json
import logging
import os
from collections import Counter
from pathlib import Path

import joblib
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

if __package__:
    from .model import LABELS, build_model, clean_text
else:
    from model import LABELS, build_model, clean_text

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def _validated_record(record: object, source: Path) -> tuple[str, str]:
    if not isinstance(record, dict):
        raise ValueError(f"{source} must contain records as JSON objects.")
    text = record.get("text")
    label = record.get("label")
    if not isinstance(text, str) or not isinstance(label, str):
        raise ValueError(f"{source} records must contain string text and label fields.")
    return clean_text(text), label.strip()


def _json_records(value: object, source: Path) -> list[tuple[str, str]]:
    if isinstance(value, dict):
        value = value.get("records", value.get("data", [value]))
    if not isinstance(value, list):
        raise ValueError(f"{source} must be a JSON array, an object with records/data, or one record.")
    return [_validated_record(record, source) for record in value]


def load_training_rows(training_dir: Path) -> tuple[list[str], list[str]]:
    """Read labeled CSV/JSON/JSONL objects downloaded into a training channel."""
    if not training_dir.is_dir():
        raise ValueError(f"Training channel directory does not exist: {training_dir}")

    rows: list[tuple[str, str]] = []
    for source in sorted(training_dir.rglob("*")):
        if not source.is_file():
            continue
        suffix = source.suffix.lower()
        if suffix == ".csv":
            with source.open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                if not reader.fieldnames or not {"text", "label"}.issubset(reader.fieldnames):
                    raise ValueError(f"{source} must have text and label CSV columns.")
                rows.extend(_validated_record(record, source) for record in reader)
        elif suffix in {".jsonl", ".ndjson"}:
            with source.open(encoding="utf-8") as stream:
                for line_number, line in enumerate(stream, start=1):
                    if line.strip():
                        try:
                            rows.append(_validated_record(json.loads(line), source))
                        except json.JSONDecodeError as error:
                            raise ValueError(
                                f"{source}:{line_number} is not valid JSON."
                            ) from error
        elif suffix == ".json":
            with source.open(encoding="utf-8") as stream:
                rows.extend(_json_records(json.load(stream), source))
        else:
            logger.info("Skipping unsupported training object", extra={"path": str(source)})

    if not rows:
        raise ValueError(
            f"No labeled CSV, JSON, or JSONL records found in {training_dir}."
        )
    texts, labels = zip(*rows)
    return list(texts), list(labels)


def train(training_dir: Path, model_dir: Path, output_dir: Path) -> dict:
    """Fit the project pipeline and save the endpoint model and evaluation report."""
    texts, labels = load_training_rows(training_dir)
    unknown = set(labels) - set(LABELS)
    if unknown:
        raise ValueError(f"Unknown labels: {sorted(unknown)}")
    if len(set(texts)) != len(texts):
        raise ValueError("Duplicate texts found; remove duplicates before training.")

    counts = Counter(labels)
    if len(counts) != len(LABELS) or min(counts.values()) < 2:
        raise ValueError("Provide at least two unique examples for each of the six labels.")
    test_rows = (len(texts) + 3) // 4
    if test_rows < len(LABELS) or len(texts) - test_rows < len(LABELS):
        raise ValueError(
            "Provide enough rows for the stratified 75/25 split to include every label "
            "in both training and evaluation data."
        )

    x_train, x_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=0.25,
        random_state=42,
        stratify=labels,
    )
    model = build_model().fit(x_train, y_train)
    predictions = model.predict(x_test)
    report = {
        "dataset_rows": len(texts),
        "train_rows": len(x_train),
        "test_rows": len(x_test),
        "classification_report": classification_report(
            y_test, predictions, labels=LABELS, output_dict=True, zero_division=0
        ),
        "labels": LABELS,
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=LABELS).tolist(),
        "warning": (
            "Predictions and evaluation depend on the supplied data; "
            "the project demo dataset is synthetic and not clinically validated."
        ),
    }

    model_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_dir / "model.joblib")
    (output_dir / "evaluation.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    logger.info(
        "Training completed",
        extra={
            "dataset_rows": len(texts),
            "train_rows": len(x_train),
            "test_rows": len(x_test),
            "macro_f1": report["classification_report"]["macro avg"]["f1-score"],
            "model_path": str(model_dir / "model.joblib"),
        },
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--training-dir",
        type=Path,
        default=Path(os.environ.get("SM_CHANNEL_TRAINING", "/opt/ml/input/data/training")),
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(os.environ.get("SM_MODEL_DIR", "/opt/ml/model")),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(os.environ.get("SM_OUTPUT_DATA_DIR", "/opt/ml/output/data")),
    )
    arguments = parser.parse_args()
    train(arguments.training_dir, arguments.model_dir, arguments.output_dir)
