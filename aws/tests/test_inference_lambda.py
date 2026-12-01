import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch


class FakeRuntime:
    def __init__(self):
        self.calls = []

    def invoke_endpoint(self, **kwargs):
        self.calls.append(kwargs)
        return {
            "Body": io.BytesIO(
                json.dumps(
                    {
                        "total": 1,
                        "summary": {"healthy": 1},
                        "predictions": [{"row": 1, "label": "healthy"}],
                    }
                ).encode("utf-8")
            )
        }


class FakeSageMaker:
    def describe_endpoint(self, **kwargs):
        return {"EndpointStatus": "InService"}


runtime = FakeRuntime()
sagemaker = FakeSageMaker()
fake_boto3 = types.ModuleType("boto3")
fake_boto3.client = lambda name: runtime if name == "sagemaker-runtime" else sagemaker
fake_botocore = types.ModuleType("botocore")
fake_exceptions = types.ModuleType("botocore.exceptions")
fake_exceptions.BotoCoreError = type("BotoCoreError", (Exception,), {})
fake_exceptions.ClientError = type("ClientError", (Exception,), {})
fake_botocore.exceptions = fake_exceptions

module_path = Path(__file__).resolve().parents[1] / "functions" / "inference" / "app.py"
module_spec = importlib.util.spec_from_file_location("aws_inference_lambda", module_path)
inference_lambda = importlib.util.module_from_spec(module_spec)
with (
    patch.dict(
        sys.modules,
        {
            "boto3": fake_boto3,
            "botocore": fake_botocore,
            "botocore.exceptions": fake_exceptions,
        },
    ),
    patch.dict(
        os.environ,
        {
            "SAGEMAKER_ENDPOINT_NAME": "test-endpoint",
            "ALLOWED_ORIGIN": "https://rchivate.github.io",
        },
    ),
):
    module_spec.loader.exec_module(inference_lambda)


class InferenceLambdaTests(unittest.TestCase):
    def setUp(self):
        runtime.calls.clear()
        self.context = types.SimpleNamespace(aws_request_id="test-request")

    def test_health_route_reports_endpoint_readiness(self):
        response = inference_lambda.handler(
            {"httpMethod": "GET", "path": "/Prod/health"},
            self.context,
        )

        self.assertEqual(response["statusCode"], 200)
        self.assertTrue(json.loads(response["body"])["configured"])
        self.assertEqual(response["headers"]["Access-Control-Allow-Origin"], "https://rchivate.github.io")

    def test_csv_route_passes_labeled_rows_to_sagemaker(self):
        response = inference_lambda.handler(
            {
                "httpMethod": "POST",
                "path": "/Prod/predict",
                "headers": {"Content-Type": "text/csv"},
                "body": 'text,label\n"I remember differently, can we check?",healthy\n',
            },
            self.context,
        )

        self.assertEqual(response["statusCode"], 200)
        forwarded = json.loads(runtime.calls[0]["Body"])
        self.assertEqual(forwarded["records"][0]["expected_label"], "healthy")
        self.assertEqual(forwarded["records"][0]["text"], "I remember differently, can we check?")

    def test_csv_route_rejects_missing_text_column(self):
        response = inference_lambda.handler(
            {
                "httpMethod": "POST",
                "path": "/Prod/predict",
                "headers": {"Content-Type": "text/csv"},
                "body": "label\nhealthy\n",
            },
            self.context,
        )

        self.assertEqual(response["statusCode"], 400)
        self.assertIn("text column", json.loads(response["body"])["error"])
        self.assertEqual(runtime.calls, [])


if __name__ == "__main__":
    unittest.main()
