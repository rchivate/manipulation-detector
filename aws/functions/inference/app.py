"""API Gateway handler that proxies validated text to a SageMaker endpoint."""

import base64
import csv
import io
import json
import logging
import os
import time

import boto3
from botocore.exceptions import BotoCoreError, ClientError

logger = logging.getLogger()
logger.setLevel(logging.INFO)

endpoint_name = os.environ.get("SAGEMAKER_ENDPOINT_NAME", "")
allowed_origin = os.environ.get("ALLOWED_ORIGIN", "https://rchivate.github.io")
sagemaker_runtime = boto3.client("sagemaker-runtime")
sagemaker = boto3.client("sagemaker")
text_columns = ("text", "cleaned_text", "conversation_text")


def _response(status_code: int, payload: dict) -> dict:
    return {
        "statusCode": status_code,
        "headers": {
            "Content-Type": "application/json",
            "Access-Control-Allow-Origin": allowed_origin,
            "Access-Control-Allow-Headers": "Content-Type",
            "Access-Control-Allow-Methods": "OPTIONS,GET,POST",
        },
        "body": json.dumps(payload),
    }


def _request_body(event: dict) -> tuple[str, str]:
    body = event.get("body")
    if event.get("isBase64Encoded"):
        if not isinstance(body, str):
            raise ValueError("Request body must be text.")
        body = base64.b64decode(body, validate=True).decode("utf-8")
    if not isinstance(body, str):
        raise ValueError("Request body must be text.")

    headers = event.get("headers") or {}
    content_type = next(
        (value for name, value in headers.items() if name.lower() == "content-type"),
        "",
    )
    return body, content_type.lower().split(";", maxsplit=1)[0].strip()


def _csv_payload(body: str) -> dict:
    reader = csv.DictReader(io.StringIO(body.lstrip("\ufeff")))
    if not reader.fieldnames:
        raise ValueError("CSV needs a header row with a text column.")

    columns = {name.strip().lower(): name for name in reader.fieldnames if name}
    text_column = next((columns[name] for name in text_columns if name in columns), None)
    if text_column is None:
        raise ValueError("CSV needs a text, cleaned_text, or conversation_text column.")

    rows = list(reader)
    if not rows:
        raise ValueError("CSV needs at least one conversation row.")
    if len(rows) > 500:
        raise ValueError("CSV is limited to 500 rows per analysis.")

    label_column = columns.get("label") or columns.get("manipulation_type")
    records = []
    for row_number, row in enumerate(rows, start=1):
        text = (row.get(text_column) or "").strip()
        if not text:
            raise ValueError(f"Row {row_number} has empty conversation text.")
        if len(text) > 10_000:
            raise ValueError(f"Row {row_number} exceeds the 10,000 character limit.")
        record = {"text": text}
        expected_label = row.get(label_column) if label_column else None
        if expected_label and expected_label.strip():
            record["expected_label"] = expected_label.strip()
        records.append(record)
    return {"records": records, "threshold": 0.25}


def _json_payload(body: str) -> dict:
    try:
        payload = json.loads(body)
    except json.JSONDecodeError as error:
        raise ValueError("Request body must contain valid JSON.") from error
    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object.")
    return payload


def _health(request_id: str | None) -> dict:
    if not endpoint_name:
        logger.error("SAGEMAKER_ENDPOINT_NAME is not configured", extra={"request_id": request_id})
        return _response(503, {"configured": False, "status": "NotConfigured"})
    try:
        endpoint = sagemaker.describe_endpoint(EndpointName=endpoint_name)
    except (BotoCoreError, ClientError):
        logger.exception(
            "Unable to check SageMaker endpoint health",
            extra={"request_id": request_id, "endpoint_name": endpoint_name},
        )
        return _response(503, {"configured": False, "status": "Unavailable"})

    status = endpoint.get("EndpointStatus", "Unknown")
    configured = status == "InService"
    logger.info(
        "Checked SageMaker endpoint health",
        extra={"request_id": request_id, "endpoint_name": endpoint_name, "status": status},
    )
    return _response(200 if configured else 503, {"configured": configured, "status": status})


def handler(event: dict, context: object) -> dict:
    """Handle endpoint health checks and text or CSV prediction requests."""
    request_id = getattr(context, "aws_request_id", None)
    method = event.get("httpMethod", "")
    path = event.get("path", "")
    if method == "GET" and path.endswith("/health"):
        return _health(request_id)
    if method and method != "POST":
        return _response(405, {"error": "Only POST /predict and GET /health are supported."})

    try:
        body, content_type = _request_body(event)
        if content_type == "text/csv":
            payload = _csv_payload(body)
        elif content_type in {"application/json", ""}:
            payload = _json_payload(body)
        else:
            return _response(415, {"error": "Content-Type must be application/json or text/csv."})
    except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as error:
        logger.info(
            "Rejected malformed prediction request",
            extra={"request_id": request_id, "reason": str(error)},
        )
        return _response(400, {"error": str(error)})

    threshold = payload.get("threshold", 0.25)
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        return _response(400, {"error": "threshold must be a number between 0 and 1."})
    if not 0 <= threshold <= 1:
        return _response(400, {"error": "threshold must be between 0 and 1."})

    records = payload.get("records")
    if records is not None:
        if not isinstance(records, list) or not 1 <= len(records) <= 500:
            return _response(400, {"error": "Provide between 1 and 500 records."})
        for record in records:
            if not isinstance(record, dict):
                return _response(400, {"error": "Each record must be a JSON object."})
            text = record.get("text")
            if not isinstance(text, str) or not text.strip():
                return _response(400, {"error": "Each record must contain nonempty text."})
            if len(text) > 10_000:
                return _response(400, {"error": "Each text must be 10,000 characters or fewer."})
            expected_label = record.get("expected_label")
            if expected_label is not None and not isinstance(expected_label, str):
                return _response(400, {"error": "expected_label must be a string."})
        model_payload = {"records": records, "threshold": threshold}
    else:
        text = payload.get("text")
        if not isinstance(text, str) or not text.strip():
            return _response(400, {"error": "Provide nonempty text."})
        if len(text) > 10_000:
            return _response(400, {"error": "Text must be 10,000 characters or fewer."})
        model_payload = {"text": text, "threshold": threshold}

    if not endpoint_name:
        logger.error("SAGEMAKER_ENDPOINT_NAME is not configured", extra={"request_id": request_id})
        return _response(503, {"error": "Prediction service is not configured."})

    started_at = time.perf_counter()
    try:
        model_body = json.dumps(model_payload).encode("utf-8")
        if len(model_body) > 5 * 1024 * 1024:
            return _response(413, {"error": "Prediction request exceeds the 5 MB limit."})
        result = sagemaker_runtime.invoke_endpoint(
            EndpointName=endpoint_name,
            ContentType="application/json",
            Accept="application/json",
            Body=model_body,
        )
        prediction = json.loads(result["Body"].read())
        if not isinstance(prediction, dict):
            raise ValueError("SageMaker returned a non-object prediction.")
    except (BotoCoreError, ClientError, ValueError, json.JSONDecodeError):
        logger.exception(
            "SageMaker prediction failed",
            extra={"request_id": request_id, "endpoint_name": endpoint_name},
        )
        return _response(502, {"error": "The prediction service could not complete the request."})

    logger.info(
        "Completed prediction",
        extra={
            "request_id": request_id,
            "endpoint_name": endpoint_name,
            "latency_ms": round((time.perf_counter() - started_at) * 1000),
        },
    )
    return _response(200, prediction)


def lambda_handler(event: dict, context: object) -> dict:
    """Compatibility alias for Lambda handler naming conventions."""
    return handler(event, context)
