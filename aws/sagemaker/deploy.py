"""Launch a SageMaker training job from S3 data and deploy its endpoint."""

import argparse
from pathlib import Path
import shutil
import tempfile

import boto3
import sagemaker
from sagemaker.inputs import TrainingInput
from sagemaker.sklearn.estimator import SKLearn
from sagemaker.sklearn.model import SKLearnModel

FRAMEWORK_VERSION = "1.4-2"
SCRIPT_DIRECTORY = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bucket", required=True, help="Name of the SAM-created S3 bucket.")
    parser.add_argument(
        "--training-s3-uri",
        help="Training data S3 prefix; defaults to s3://<bucket>/raw/.",
    )
    parser.add_argument("--role-arn", required=True, help="SageMaker execution role ARN from SAM.")
    parser.add_argument(
        "--endpoint-name",
        default="communication-pattern-endpoint",
        help="Must match the SageMakerEndpointName SAM parameter.",
    )
    parser.add_argument("--region", help="AWS region; defaults to the current AWS CLI profile.")
    parser.add_argument("--training-instance-type", default="ml.m5.large")
    parser.add_argument("--endpoint-instance-type", default="ml.m5.large")
    parser.add_argument("--endpoint-instance-count", type=int, default=1)
    arguments = parser.parse_args()

    if arguments.endpoint_instance_count < 1:
        parser.error("--endpoint-instance-count must be at least 1.")

    session = boto3.Session(region_name=arguments.region)
    sagemaker_session = sagemaker.Session(boto_session=session)
    training_uri = arguments.training_s3_uri or f"s3://{arguments.bucket}/raw/"
    with tempfile.TemporaryDirectory(prefix="communication-pattern-sagemaker-") as source_dir:
        for filename in ("train.py", "model.py", "inference.py"):
            shutil.copy2(SCRIPT_DIRECTORY / filename, Path(source_dir) / filename)

        estimator = SKLearn(
            entry_point="train.py",
            source_dir=source_dir,
            role=arguments.role_arn,
            framework_version=FRAMEWORK_VERSION,
            py_version="py3",
            instance_type=arguments.training_instance_type,
            instance_count=1,
            output_path=f"s3://{arguments.bucket}/models/",
            sagemaker_session=sagemaker_session,
            use_spot_instances=False,
            max_run=3600,
        )
        estimator.fit(
            {
                "training": TrainingInput(
                    training_uri,
                    input_mode="File",
                    content_type="application/json",
                )
            }
        )

        model = SKLearnModel(
            model_data=estimator.model_data,
            role=arguments.role_arn,
            entry_point="inference.py",
            source_dir=source_dir,
            framework_version=FRAMEWORK_VERSION,
            py_version="py3",
            sagemaker_session=sagemaker_session,
        )
        predictor = model.deploy(
            endpoint_name=arguments.endpoint_name,
            initial_instance_count=arguments.endpoint_instance_count,
            instance_type=arguments.endpoint_instance_type,
            wait=True,
        )
    print(f"Endpoint deployed: {predictor.endpoint_name}")
    print(f"Training artifacts: {estimator.model_data}")


if __name__ == "__main__":
    main()
