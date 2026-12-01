"""API Gateway handler that proxies validated text to a SageMaker endpoint."""

import base64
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


def _response(status_code: int, payload: dict) -> dict:
    return {
        "statusCode": status_code,
        "headers": {
            "Content-Type": "application/json",
            "Access-Control-Allow-Origin": allowed_origin,
            "Access-Control-Allow-Headers": "Content-Type",
            "Access-Control-Allow-Methods": "OPTIONS,POST",
        },
        "body": json.dumps(payload),
    }


def _request_body(event: dict) -> dict:
    body = event.get("body")
    if event.get("isBase64Encoded"):
        if not isinstance(body, str):
            raise ValueError("Request body must be a JSON object.")
        body = base64.b64decode(body, validate=True).decode("utf-8")
    if isinstance(body, str):
        body = json.loads(body)
    if not isinstance(body, dict):
        raise ValueError("Request body must be a JSON object.")
    return body


def handler(event: dict, context: object) -> dict:
    """Validate POST /predict input and return the SageMaker model response."""
    request_id = getattr(context, "aws_request_id", None)
    try:
        payload = _request_body(event)
    except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as error:
        logger.info(
            "Rejected malformed prediction request",
            extra={"request_id": request_id, "reason": str(error)},
        )
        return _response(400, {"error": str(error)})

    text = payload.get("text")
    threshold = payload.get("threshold", 0.25)
    if not isinstance(text, str) or not text.strip():
        return _response(400, {"error": "Provide nonempty text."})
    if len(text) > 10_000:
        return _response(400, {"error": "Text must be 10,000 characters or fewer."})
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        return _response(400, {"error": "threshold must be a number between 0 and 1."})
    if not 0 <= threshold <= 1:
        return _response(400, {"error": "threshold must be between 0 and 1."})
    if not endpoint_name:
        logger.error("SAGEMAKER_ENDPOINT_NAME is not configured", extra={"request_id": request_id})
        return _response(503, {"error": "Prediction service is not configured."})

    started_at = time.perf_counter()
    try:
        result = sagemaker_runtime.invoke_endpoint(
            EndpointName=endpoint_name,
            ContentType="application/json",
            Accept="application/json",
            Body=json.dumps({"text": text, "threshold": threshold}).encode("utf-8"),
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
