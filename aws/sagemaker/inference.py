"""SageMaker scikit-learn model-server handlers."""

import json
import logging
from pathlib import Path

import joblib

if __package__:
    from .model import predict_batch, predict_text
else:
    from model import predict_batch, predict_text

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def model_fn(model_dir: str):
    """Load the trusted serialized pipeline produced by train.py."""
    model_path = Path(model_dir) / "model.joblib"
    if not model_path.is_file():
        raise FileNotFoundError(f"SageMaker model artifact not found: {model_path}")
    model = joblib.load(model_path)
    logger.info("Loaded model artifact", extra={"model_path": str(model_path)})
    return model


def input_fn(request_body: str, content_type: str) -> dict:
    """Parse a JSON request containing text and an optional threshold."""
    if content_type.split(";", maxsplit=1)[0].strip().lower() != "application/json":
        raise ValueError("Content-Type must be application/json.")
    try:
        payload = json.loads(request_body)
    except json.JSONDecodeError as error:
        raise ValueError("Request body must contain valid JSON.") from error
    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object.")

    threshold = payload.get("threshold", 0.25)
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ValueError("threshold must be a number between 0 and 1.")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1.")

    if "records" in payload:
        records = payload["records"]
        if not isinstance(records, list) or not 1 <= len(records) <= 500:
            raise ValueError("Provide between 1 and 500 records.")
        for record in records:
            if not isinstance(record, dict):
                raise ValueError("Each record must be a JSON object.")
            text = record.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Each record must contain nonempty text.")
            if len(text) > 10_000:
                raise ValueError("Each text value must be 10,000 characters or fewer.")
            expected_label = record.get("expected_label")
            if expected_label is not None and not isinstance(expected_label, str):
                raise ValueError("expected_label must be a string.")
        return {"records": records, "threshold": threshold}

    text = payload.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Provide nonempty text.")
    if len(text) > 10_000:
        raise ValueError("Text must be 10,000 characters or fewer.")
    return {"text": text, "threshold": threshold}


def predict_fn(input_data: dict, model) -> dict:
    """Return model labels, class scores, and influential phrase estimates."""
    if "records" in input_data:
        return predict_batch(model, input_data["records"], input_data["threshold"])
    return predict_text(model, input_data["text"], input_data["threshold"])


def output_fn(prediction: dict, accept: str) -> tuple[str, str]:
    """Serialize prediction results as JSON for the SageMaker runtime API."""
    if accept.split(";", maxsplit=1)[0].strip().lower() not in {
        "application/json",
        "*/*",
    }:
        raise ValueError("Accept must be application/json.")
    return json.dumps(prediction), "application/json"
