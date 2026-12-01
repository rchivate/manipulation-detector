# AWS SAM deployment

This deployment creates an S3 data ingester, a public API Gateway `POST /predict` route, and a Lambda that calls a SageMaker endpoint. The workspace did not contain a standalone external data API script. Set `ApiUrl` to a public unauthenticated HTTPS API you own to enable hourly ingestion; leaving it empty keeps the schedule disabled until a source is available.

## What the API must return

The ingester stores each response verbatim in `s3://<bucket>/raw/YYYY/MM/DD/HH/`. Supported training objects are CSV, JSON, or JSON Lines with `text` and `label` fields. JSON can be an array of records, one record, or an object containing a `records` or `data` array. The model requires at least two distinct labeled examples for each of its six labels:

`healthy`, `gaslighting`, `guilt_tripping`, `emotional_blackmail`, `emotional_pressure`, `blame_shifting`.

The bundled CSVs are synthetic demo data. For initial testing, upload the labeled training CSV to the bucket's `raw/` prefix before starting the SageMaker job. Real unlabeled API data cannot train this classifier until it has been labeled.

## Prerequisites

- AWS CLI v2 and AWS SAM CLI installed
- Python 3.10+ and Node/Docker are not needed for this AWS deployment
- An AWS account/region with permissions to create SAM, Lambda, API Gateway, S3, IAM, CloudWatch Logs, and SageMaker resources
- IAM permission to pass the generated SageMaker execution role to SageMaker (`iam:PassRole`)
- Permission for the SageMaker SDK caller to upload its small source bundle to the SageMaker default S3 bucket
- SageMaker training and endpoint instance capacity/quota in the selected region

Configure credentials in PowerShell. Leave `API_URL` empty if you do not have an ingestion API yet:

```powershell
aws configure
aws sts get-caller-identity
$env:AWS_REGION = "us-east-1"
$env:API_URL = ""
$env:SAGEMAKER_ENDPOINT_NAME = "communication-pattern-endpoint"
```

When set, `API_URL` must be a public HTTPS endpoint that accepts an unauthenticated GET request; do not put credentials in the URL.

## Build and deploy the SAM stack

Run these commands from the repository root:

```powershell
python -m unittest discover -s aws/tests -v
sam validate --template-file aws/template.yaml
sam build --template-file aws/template.yaml
sam deploy --guided --template-file .aws-sam/build/template.yaml --stack-name communication-pattern-detector --region $env:AWS_REGION --capabilities CAPABILITY_IAM --parameter-overrides ApiUrl=$env:API_URL SageMakerEndpointName=$env:SAGEMAKER_ENDPOINT_NAME
```

During `sam deploy --guided`, accept or choose the stack's change-set confirmation and save the prompted defaults if desired. The stack creates the private S3 bucket, EventBridge rule, both Lambda functions, REST API, CloudWatch log groups, and the scoped SageMaker execution role. The hourly rule is disabled while `API_URL` is empty and enabled when a URL is provided. The API's default browser origin is `https://rchivate.github.io`; set the `AllowedOrigin` parameter if your frontend uses another origin.

Retrieve the stack outputs:

```powershell
aws cloudformation describe-stacks --stack-name communication-pattern-detector --region $env:AWS_REGION --query "Stacks[0].Outputs" --output table
```

Copy the `RawDataBucketName`, `SageMakerExecutionRoleArn`, and `PredictionApiUrl` output values for the next steps.

## Upload labeled training data

The training API must return labeled data, or upload a labeled CSV directly. For example, from the repository root:

```powershell
$env:S3_BUCKET = "replace-with-RawDataBucketName-output"
aws s3 cp model/manipulation_detector/data/sample.csv "s3://$($env:S3_BUCKET)/raw/demo/sample.csv" --region $env:AWS_REGION
```

The demo file has synthetic text and is intended only to verify the pipeline. Replace it with correctly labeled, consented data for any meaningful experiment. The hourly ingestion stores API response objects under the same `raw/` prefix and does not infer or assign labels.

## Train and deploy the SageMaker endpoint

Create a separate local Python environment for the SageMaker SDK, then run the deployment script from the repository root:

```powershell
python -m venv aws/.venv
.\aws\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r aws/sagemaker/requirements.txt
$env:SAGEMAKER_ROLE_ARN = "replace-with-SageMakerExecutionRoleArn-output"
python aws/sagemaker/deploy.py --bucket $env:S3_BUCKET --training-s3-uri "s3://$($env:S3_BUCKET)/raw/" --role-arn $env:SAGEMAKER_ROLE_ARN --endpoint-name $env:SAGEMAKER_ENDPOINT_NAME --region $env:AWS_REGION
```

The job reads supported labeled objects from S3, writes the serialized model to the SageMaker training artifact under `s3://<bucket>/models/`, and creates the real-time endpoint. The entrypoint mirrors the repository's TF-IDF unigram/bigram and balanced logistic-regression pipeline, using the SageMaker Scikit-learn `1.4-2` container. Training and endpoint instances incur AWS charges while running.

The Lambda stack was configured with the endpoint name above. If you choose a different endpoint name, update the `SageMakerEndpointName` SAM parameter and deploy again:

```powershell
sam build --template-file aws/template.yaml
sam deploy --template-file .aws-sam/build/template.yaml --stack-name communication-pattern-detector --region $env:AWS_REGION --capabilities CAPABILITY_IAM --parameter-overrides ApiUrl=$env:API_URL SageMakerEndpointName=$env:SAGEMAKER_ENDPOINT_NAME AllowedOrigin=https://rchivate.github.io
```

## Connect the GitHub Pages site

The website's static build calls API Gateway only when `NEXT_PUBLIC_PREDICTION_API_URL` is set. In GitHub, open **Settings → Secrets and variables → Actions → Variables**, add a repository variable named `PREDICTION_API_URL`, and set its value to the `PredictionApiUrl` CloudFormation output (the base URL ending in `/Prod`, without `/predict`). This URL is public configuration, not a credential. The Pages workflow passes the variable to the static build.

After setting it, rerun **Deploy Next.js site to Pages** in the Actions tab. The browser checks `GET /health`; the UI enables analysis only when the SageMaker endpoint is `InService`. Text predictions use JSON; CSV analysis uploads CSV text and is limited to 3 MB and 500 rows in the static AWS-connected site. API Gateway CORS allows `https://rchivate.github.io` by default.

## Call the prediction API

Set the API base URL to the `PredictionApiUrl` output. The URL already includes the `Prod` stage; the route is `/predict`.

```powershell
$env:PREDICTION_API_URL = "replace-with-PredictionApiUrl-output"
Invoke-RestMethod -Method Post -Uri "$($env:PREDICTION_API_URL)/predict" -ContentType "application/json" -Body (@{ text = "I remember our meeting differently. Can we review the notes?"; threshold = 0.25 } | ConvertTo-Json)
```

Responses include the predicted pattern, top candidate, model scores, influential phrases, and a responsible-use notice. Scores are model outputs, not calibrated likelihoods of intent or harm. The route is publicly reachable and currently has no user authentication; protect it with an authorizer or other access controls before using private text or exposing it broadly.

## Logs, errors, and cleanup

Both Lambda functions use JSON application logs with 30-day CloudWatch retention. Ingestion failures are re-raised after logging; prediction input errors return HTTP 400, while SageMaker failures are logged and return HTTP 502. The API does not log submitted text. View logs in `/aws/lambda/communication-pattern-detector-ingestion` and `/aws/lambda/communication-pattern-detector-inference`.

SageMaker real-time endpoints continue to incur charges until deleted. Remove the endpoint first, then empty the retained S3 bucket if you want to delete its data, and finally delete the SAM stack:

```powershell
aws sagemaker delete-endpoint --endpoint-name $env:SAGEMAKER_ENDPOINT_NAME --region $env:AWS_REGION
aws s3 rm "s3://$($env:S3_BUCKET)" --recursive --region $env:AWS_REGION
sam delete --stack-name communication-pattern-detector --region $env:AWS_REGION
aws s3 rb "s3://$($env:S3_BUCKET)" --region $env:AWS_REGION
```
