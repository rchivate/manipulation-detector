"""Fetch an HTTPS API response and archive it in S3."""

import logging
import os
from datetime import datetime, timezone
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen
from uuid import uuid4

import boto3
from botocore.exceptions import BotoCoreError, ClientError

logger = logging.getLogger()
logger.setLevel(logging.INFO)

s3 = boto3.client("s3")
api_url = os.environ.get("API_URL", "")
bucket_name = os.environ.get("BUCKET_NAME", "")
max_response_bytes = int(os.environ.get("MAX_RESPONSE_BYTES", "10485760"))


def _object_extension(content_type: str) -> str:
    """Choose the supported training-file extension from an HTTP media type."""
    normalized_type = content_type.lower().split(";", maxsplit=1)[0].strip()
    if "ndjson" in normalized_type or "jsonl" in normalized_type:
        return ".jsonl"
    if "json" in normalized_type:
        return ".json"
    if "csv" in normalized_type:
        return ".csv"
    return ".bin"


def handler(event: dict, context: object) -> dict:
    """Retrieve the configured API response and store it with a UTC timestamp."""
    del event
    if not api_url or urlparse(api_url).scheme != "https" or not bucket_name:
        raise ValueError("API_URL must be HTTPS and BUCKET_NAME must be configured.")
    if max_response_bytes < 1:
        raise ValueError("MAX_RESPONSE_BYTES must be positive.")

    started_at = datetime.now(timezone.utc)
    request = Request(
        api_url,
        headers={
            "Accept": "application/json, application/x-ndjson, text/csv",
            "User-Agent": "communication-pattern-data-ingestion/1.0",
        },
    )
    try:
        with urlopen(request, timeout=45) as response:
            content_type = response.headers.get("Content-Type", "application/octet-stream")
            body = response.read(max_response_bytes + 1)
            if len(body) > max_response_bytes:
                raise ValueError(
                    f"API response exceeded the configured {max_response_bytes}-byte limit."
                )
            status_code = response.status
    except HTTPError:
        logger.exception(
            "API request failed with an HTTP error",
            extra={"request_id": getattr(context, "aws_request_id", None)},
        )
        raise
    except (URLError, TimeoutError, ValueError):
        logger.exception(
            "API request or response validation failed",
            extra={"request_id": getattr(context, "aws_request_id", None)},
        )
        raise

    timestamp = started_at.strftime("%Y/%m/%d/%H")
    filename = f"{started_at.strftime('%M%S')}-{uuid4().hex}{_object_extension(content_type)}"
    object_key = f"raw/{timestamp}/{filename}"
    try:
        s3.put_object(
            Bucket=bucket_name,
            Key=object_key,
            Body=body,
            ContentType=content_type,
            ServerSideEncryption="AES256",
        )
    except (BotoCoreError, ClientError):
        logger.exception(
            "Unable to archive API response",
            extra={
                "request_id": getattr(context, "aws_request_id", None),
                "s3_bucket": bucket_name,
                "s3_key": object_key,
            },
        )
        raise

    elapsed_ms = round((datetime.now(timezone.utc) - started_at).total_seconds() * 1000)
    logger.info(
        "Archived API response",
        extra={
            "request_id": getattr(context, "aws_request_id", None),
            "status_code": status_code,
            "s3_bucket": bucket_name,
            "s3_key": object_key,
            "response_bytes": len(body),
            "elapsed_ms": elapsed_ms,
        },
    )
    return {
        "bucket": bucket_name,
        "key": object_key,
        "response_bytes": len(body),
        "status_code": status_code,
    }


def lambda_handler(event: dict, context: object) -> dict:
    """Compatibility alias for Lambda handler naming conventions."""
    return handler(event, context)
