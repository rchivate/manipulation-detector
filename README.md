# Manipulation Detector

<div align="center">

**A local communication-pattern classifier for exploring potentially manipulative language**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Next.js](https://img.shields.io/badge/Next.js-16-black.svg)](https://nextjs.org/)

</div>

Manipulation Detector uses TF-IDF features and logistic regression to classify text into six communication patterns:

| Pattern | Description |
| --- | --- |
| `healthy` | Respectful, collaborative, or direct communication |
| `gaslighting` | Language that questions another person's memory or reality |
| `guilt_tripping` | Language that uses obligation or undeserved guilt |
| `emotional_blackmail` | Threats or pressure tied to compliance |
| `emotional_pressure` | Urgency or coercive pressure to obtain agreement |
| `blame_shifting` | Redirecting responsibility or fault onto another person |

The project includes a Python model, a FastAPI text interface, a CSV prediction CLI, and a Next.js web interface.

**Live website:** [https://rchivate.github.io/manipulation-detector/](https://rchivate.github.io/manipulation-detector/)

> [!IMPORTANT]
> This is a synthetic demonstration, not a clinical or forensic tool. Predictions describe statistical language patterns and cannot establish intent, truth, danger, or a person's psychological state. Do not use them for diagnosis, employment decisions, discipline, or safety decisions.

## Table of Contents

- [Quick Start](#quick-start)
- [Choose an Interface](#choose-an-interface)
- [CSV Format](#csv-format)
- [Model Training](#model-training)
- [Model Performance](#model-performance)
- [Website Features](#website-features)
- [End-to-End Tutorial](#end-to-end-tutorial)
- [Major Classes and Functions](#major-classes-and-functions)
- [Prediction Output](#prediction-output)
- [Configuration](#configuration)
- [Project Structure](#project-structure)
- [Dataset and Research Limitations](#dataset-and-research-limitations)
- [AWS SAM Deployment](#aws-sam-deployment)
- [Troubleshooting](#troubleshooting)
- [Team](#team)
- [License](#license)

## Quick Start

### Requirements

- Python 3.10 or newer
- Node.js 20 or newer
- npm
- Git

Verify the tools:

```powershell
python --version
node --version
npm --version
git --version
```

### 1. Clone the repository

```powershell
git clone https://github.com/rchivate/manipulation-detector.git
cd manipulation-detector
```

### 2. Set up Python

From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r model/manipulation_detector/requirements.txt
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r model/manipulation_detector/requirements.txt
```

### 3. Train the included demo model

```powershell
cd model/manipulation_detector
python -m src.train
```

This creates:

- `models/model.joblib` - the trained classifier
- `models/evaluation.json` - evaluation metrics and a confusion matrix

You can return to the repository root with `cd ../..`.

### 4. Run an interface

For the browser-based website, open a second terminal and run:

```powershell
cd manipulation-detector-website
npm ci
npm run dev
```

Visit [http://localhost:3000](http://localhost:3000).

For the standalone FastAPI interface, run:

```powershell
cd model/manipulation_detector
python -m uvicorn src.app:app --host 127.0.0.1 --port 8000
```

Visit [http://127.0.0.1:8000](http://127.0.0.1:8000) or open the interactive docs at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

## Choose an Interface

### Next.js website

Best for uploading and analyzing CSV files. It serves the model through the Next.js API routes, which start the Python prediction module locally.

```powershell
cd manipulation-detector-website
npm ci
npm run dev
```

The CSV upload is limited to 25 MB and 500 rows.

### FastAPI interface

Best for submitting one message or testing the API.

```powershell
cd model/manipulation_detector
python -m uvicorn src.app:app --host 127.0.0.1 --port 8000
```

Example request:

```json
{
  "text": "If you refuse, I will tell everyone your secret.",
  "threshold": 0.25
}
```

The endpoint is `POST http://127.0.0.1:8000/predict`. Text must contain 1 to 10,000 characters.

### Command line

Predict one message:

```powershell
cd model/manipulation_detector
python -m src.predict "I remember our meeting differently. Can we review the notes?"
```

Set an uncertainty threshold:

```powershell
python -m src.predict "Your concern is unreasonable." --threshold 0.25
```

Predict rows from a CSV:

```powershell
Get-Content data/sample.csv | python -m src.web_predict
```

macOS/Linux:

```bash
python -m src.web_predict < data/sample.csv
```

Check model readiness:

```powershell
python -m src.web_predict --health
```

## CSV Format

CSV files must contain one of these text columns:

| Column | Required |
| --- | --- |
| `text` | Preferred |
| `cleaned_text` | Accepted |
| `conversation_text` | Accepted |

`label` and `manipulation_type` are optional. When present, they are copied into the response as `expected_label` for comparison and are not used as model features.

Example:

```csv
text,label
"I disagree with your account, but we can review the notes.",healthy
"That never happened; you are imagining the whole conversation.",gaslighting
```

Rules:

- At least one row
- No more than 500 rows
- No empty text values
- UTF-8 encoding is recommended
- A UTF-8 byte-order mark is supported
- Maximum Next.js upload size: 25 MB

The bundled sample is `model/manipulation_detector/data/sample.csv`.

An additional balanced upload example is available at
`model/manipulation_detector/data/manipulation-sample.csv`. It contains 48 rows,
with 8 examples for each of the six patterns. The website offers download and
"load into workspace" actions for both CSV files.

## Model Training

Train the bundled synthetic dataset:

```powershell
cd model/manipulation_detector
python -m src.train
```

Train a custom labeled dataset:

```powershell
python -m src.train --data C:\path\to\data.csv --output models
```

Custom data requirements:

- UTF-8 CSV with `text,label` columns
- All six supported labels
- At least two examples per label
- Unique cleaned text
- Six-class label names exactly as listed above

The training script:

1. Cleans repeated whitespace
2. Rejects duplicates and unknown labels
3. Creates a stratified 75/25 train/test split with a fixed random seed
4. Trains unigram/bigram TF-IDF features with balanced logistic regression
5. Saves the model and evaluation report

## Model Performance

The current artifact was trained on the 240-row synthetic dataset with 40 examples per label.

| Metric | Result |
| --- | ---: |
| Holdout accuracy | 70.0% |
| Holdout weighted F1 | 69.1% |
| Holdout macro F1 | 69.1% |
| Repeated 5-fold cross-validation accuracy | 74.08% |
| Repeated 5-fold cross-validation macro F1 | 73.67% |
| Training rows | 180 |
| Holdout test rows | 60 |

The fixed holdout used a stratified 75/25 split with random seed 42. Repeated cross-validation used 5 folds and 5 repetitions. These numbers are from synthetic demonstration text and are not evidence that the model works reliably in real relationships, workplaces, clinical settings, or safety-critical contexts.

Per-class fixed-holdout F1 scores:

| Label | Precision | Recall | F1 | Test support |
| --- | ---: | ---: | ---: | ---: |
| `healthy` | 71.4% | 50.0% | 58.8% | 10 |
| `gaslighting` | 63.6% | 70.0% | 66.7% | 10 |
| `guilt_tripping` | 70.0% | 70.0% | 70.0% | 10 |
| `emotional_blackmail` | 83.3% | 100.0% | 90.9% | 10 |
| `emotional_pressure` | 62.5% | 50.0% | 55.6% | 10 |
| `blame_shifting` | 66.7% | 80.0% | 72.7% | 10 |

These metrics may vary if the dataset or dependency versions change. Accuracy can hide uneven performance in smaller or real-world populations, while a macro F1 gives each label equal weight.

The model uses the following conservative linear configuration:

- TF-IDF unigrams and bigrams
- Sublinear term frequency
- Balanced logistic regression
- `C=1.0`
- Maximum 2,000 iterations
- Fixed random seed 42

Parameter comparisons with stronger or weaker regularization, trigrams, character n-grams, Naive Bayes, and linear-SVM-style alternatives did not justify a more complex default. The model is intentionally small and interpretable rather than tuned to a synthetic dataset.

## Website Features

The Next.js interface under `manipulation-detector-website/` provides:

- A custom phrase/short-conversation text box, limited to 10,000 characters
- CSV drag-and-drop or file browsing
- An `Analyze data` button directly below the dataset dropzone
- A separate `Analyze phrase` button
- A downloadable and loadable 240-row training dataset
- A downloadable and loadable 48-row balanced example with 8 rows per label
- Model connection status
- Per-row predicted pattern and confidence
- Predicted pattern counts for CSV analysis
- Optional provided-label comparison
- Influential phrases for each individual prediction
- An expandable **View all model scores** section sorted from highest to lowest
- A bottom **View model statistics and key features** dropdown
- Model-wide strongest TF-IDF words and word pairs grouped by all six labels
- Holdout and repeated cross-validation statistics
- A persistent bottom disclaimer explaining that predictions are not judgments about intent or harm

In the all-scores display, the percentage is the model's class score. It is not a calibrated probability of manipulation, danger, intent, or truth. A score of 35% does not mean the model is "35% sure" in a real-world clinical sense.

## End-to-End Tutorial

The following example assumes you are starting from the repository root and have activated the Python virtual environment.

### Tutorial 1: Train and evaluate

1. Enter the Python project:

   ```powershell
   cd model/manipulation_detector
   ```

2. Confirm that the sample data contains `text` and `label` columns:

   ```powershell
   Get-Content data/sample.csv -Head 6
   ```

3. Train the included demo model:

   ```powershell
   python -m src.train --data data/sample.csv --output models
   ```

4. Inspect the saved evaluation report:

   ```powershell
   python -m json.tool models/evaluation.json
   ```

   Look at `classification_report` for precision, recall, and F1, and compare the diagonal values in `confusion_matrix` to the off-diagonal values. The bundled 240-row dataset is larger but is still synthetic and should not be treated as real-world validation.

### Tutorial 2: Make a single prediction

From `model/manipulation_detector`, run:

```powershell
python -m src.predict "That never happened; you are imagining the whole conversation." --threshold 0.25
```

The JSON output identifies the selected label, top candidate, confidence, all class scores, and influential phrases. Try several examples and do not interpret disagreement or a low score as proof of manipulation.

### Tutorial 3: Predict a CSV

Create a file named `my_conversations.csv`:

```csv
text,label
"I remember differently. Can we review the notes?",healthy
"Everyone knows your memory is unreliable.",gaslighting
"I did so much for you; you owe me an answer.",guilt_tripping
```

Then run:

```powershell
Get-Content my_conversations.csv | python -m src.web_predict
```

Optional `label` values are returned in `expected_label` for comparison. They are never given to the classifier as features.

### Tutorial 4: Use the FastAPI service

Start the service:

```powershell
python -m uvicorn src.app:app --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs), choose `POST /predict`, and submit:

```json
{
  "text": "If you refuse, I will tell everyone your secret.",
  "threshold": 0.25
}
```

You can also use PowerShell:

```powershell
Invoke-RestMethod `
  -Method Post `
  -Uri "http://127.0.0.1:8000/predict" `
  -ContentType "application/json" `
  -Body '{"text":"I hope you will listen because I did everything for you.","threshold":0.25}'
```

### Tutorial 5: Train on your own data

Prepare a UTF-8 CSV with `text` and `label` columns. Use exactly the six supported label names. Include at least two rows and preferably substantially more examples for every label:

```csv
text,label
"I respect your choice even though I disagree.",healthy
"That never happened; you are remembering it wrong.",gaslighting
"After everything I gave you, I expected more.",guilt_tripping
"If you leave, I will expose this secret.",emotional_blackmail
"You need to decide immediately or lose your chance.",emotional_pressure
"This problem is your fault, not mine.",blame_shifting
```

Run:

```powershell
python -m src.train --data C:\path\to\your-data.csv --output C:\path\to\models
```

To use that model for later predictions, set `MODEL_PATH`:

```powershell
$env:MODEL_PATH = "C:\path\to\models\model.joblib"
python -m src.predict "I hope we can discuss this calmly."
```

Keep related conversations, people, or sources together when making train/test splits. The included script uses a random split, so it is appropriate for a runnable demo but not for a final study of related dialogues.

### When things go wrong

1. Run `python -m src.web_predict --health` to confirm that Joblib can load the model.
2. Check [model state](#python-model-is-missing) if the model is missing.
3. Re-run training after changing CSV labels or text.
4. Verify that text is nonempty and the CSV has an accepted text column.
5. Check the terminal for the full error, not only the API or website message.
6. Open `models/evaluation.json` and verify that all six labels have test support.
7. Do not assume that a correct-looking label proves intent; inspect context and the demo dataset limitations.

## Major Classes and Functions

The core package is in [model/manipulation_detector/src/](/C:/Users/Chiva/OneDrive/Desktop/manipulation-detector/model/manipulation_detector/src).

### `DataPreprocessor`

`DataPreprocessor.clean(text)` validates that the input is a nonempty string, collapses repeated whitespace, and trims surrounding whitespace. It raises `ValueError` for invalid input.

`DataPreprocessor.tokenize(text)` calls `clean`, lowercases the text, and returns regex-based words for inspection. This helper is not the model's fitted tokenizer.

### `build_model`

`build_model()` creates an unfitted scikit-learn pipeline. A `TfidfVectorizer` learns unigrams and bigrams with sublinear term frequency, then a `LogisticRegression` classifier learns class scores with balanced class weights, `C=1.0`, and a fixed random state. This setting improved repeated cross-validation on the 240-row sample compared with stronger regularization, while retaining a simple linear model and fixed random seed rather than a more complex architecture.

### `train`

`train(data_path, output_dir, test_size=0.25)` reads a UTF-8 CSV, validates labels and cleaned text, rejects duplicate text, requires all six labels with at least two rows each, creates a stratified split, fits the pipeline, calculates precision/recall/F1/confusion-matrix values, and saves `model.joblib` and `evaluation.json`.

### `ManipulationDetector`

`ManipulationDetector(model_path)` records a model location and lazily loads the pipeline. `load_model()` deserializes and caches the trusted Joblib artifact only when first needed.

`predict_manipulation(text, threshold=0.25)` cleans text, obtains class probabilities, chooses the strongest class, and returns `uncertain` instead of a named label when the strongest score is below the threshold. It also returns per-class scores and an explanatory notice.

`get_prediction_explanation(text, label, limit=5)` transforms text with the fitted TF-IDF vectorizer, multiplies present feature values by that class's model coefficients, and returns the largest positive contributions. These are association weights, not exact text spans or causal explanations.

### CSV and interface helpers

`get_detector()` in `src/web_predict.py` checks `MODEL_PATH`, creates the bundled model by training `data/sample.csv` if needed, and returns a detector.

`predict_csv(contents)` validates CSV headers and row counts, chooses the first accepted text column, rejects empty rows, and returns a summary plus per-row predictions.

The `main()` entry points in `predict.py` and `web_predict.py` parse command-line arguments and print JSON. `src/app.py` exposes `POST /predict` and maps invalid input to HTTP 400 or a missing model to HTTP 503.

## Prediction Output

Predictions can contain:

```json
{
  "label": "uncertain",
  "top_candidate": "emotional_blackmail",
  "confidence": 0.3432,
  "scores": {},
  "influential_phrases": [],
  "notice": "Pattern classification only"
}
```

- `label` is the predicted class, or `uncertain` below the threshold
- `top_candidate` is the strongest class regardless of threshold
- `confidence` is the selected class probability
- `scores` contains each class's model score
- `influential_phrases` lists positively weighted TF-IDF features
- `notice` explains the limitations of the prediction

The default threshold is `0.25`. A threshold only controls when the result becomes `uncertain`; scores are not validated probabilities of real-world manipulation.

## Configuration

| Variable | Used by | Purpose |
| --- | --- | --- |
| `MODEL_PATH` | Python API and CSV module | Path to `model.joblib` |
| `MODEL_PYTHON` | Next.js API route | Python executable name or full path |
| `PYTHON` | Next.js API route | Fallback Python executable name or path |

Examples on Windows:

```powershell
$env:MODEL_PYTHON = "C:\Users\you\project\.venv\Scripts\python.exe"
$env:MODEL_PATH = "C:\Users\you\project\model\manipulation_detector\models\model.joblib"
```

For the Next.js route, if `MODEL_PYTHON` is not set, it checks `PYTHON`, then falls back to `python`.

## Project Structure

```text
manipulation-detector/
|-- README.md
|-- LICENSE
|-- data-analysis/
|   |-- data_cleaning.py
|   |-- eda.py
|   |-- eda_analysis.py
|   `-- cleaned dataset.csv
|-- model/manipulation_detector/
|   |-- data/
|   |   |-- sample.csv
|   |   `-- manipulation-sample.csv
|   |-- models/
|   |   |-- model.joblib
|   |   `-- evaluation.json
|   |-- src/
|   |   |-- model.py
|   |   |-- train.py
|   |   |-- predict.py
|   |   |-- web_predict.py
|   |   `-- app.py
|   `-- requirements.txt
`-- manipulation-detector-website/
    |-- app/
    |   |-- page.tsx
    |   `-- api/
    |-- package.json
    `-- package-lock.json
```

## Dataset and Research Limitations

The bundled dataset contains 240 synthetic examples: 40 examples for each of the six labels. It is intended to demonstrate the pipeline, not to validate real-world manipulation detection.

The Kaggle dataset explored during this project is:

[Psychological Manipulation Conversations Dataset](https://www.kaggle.com/datasets/tatheerabbas/psychological-manipulation-conversations-dataset)

Before using external conversation data:

- Follow the dataset's license and use terms
- Obtain appropriate consent
- Remove identifying and sensitive details
- Keep data from the same person or conversation together during splitting
- Document label definitions and annotation procedures
- Report that the included synthetic data is not evidence of real-world validity

Known limitations include:

- Sarcasm and irony
- Cultural and linguistic differences
- Missing conversation context
- Repeated patterns across messages
- Unclear or overlapping categories
- Short, formulaic synthetic examples
- False positives and false negatives
- No calibrated estimate of manipulation or intent

Influential phrases reflect model associations. They are not explanations of a speaker's motive or causation.

## Troubleshooting

### Website reports "Model not connected"

Run the Next.js app from `manipulation-detector-website/` and confirm Python can be started from the active environment.

```powershell
python -m src.web_predict --health
```

If `python` is not on `PATH`, set `MODEL_PYTHON` to your virtual environment's executable before starting Next.js.

### Python model is missing

From `model/manipulation_detector/`, run:

```powershell
python -m src.train
```

The website and CSV module can train the bundled demo automatically if the model file is missing.

### PowerShell cannot activate the virtual environment

Allow the activation script for the current process:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### Next.js dependencies will not install

Use Node.js 20 or newer, then cleanly restore the lockfile-defined packages:

```powershell
cd manipulation-detector-website
npm ci
```

### Static deployment

The GitHub Pages deployment is a static export under `/manipulation-detector`. It serves the interface and downloadable sample datasets, but cannot run the Next.js prediction routes or the Python model. The live Pages site therefore does not perform predictions. Run the website locally using the steps above, or use the AWS inference API described below.

## AWS SAM Deployment

The optional [AWS deployment](aws/DEPLOY.md) provides a separate serverless ingestion and prediction API:

- EventBridge invokes an ingestion Lambda hourly; it archives the configured HTTPS API response in a private, encrypted S3 bucket.
- A SageMaker training job reads labeled CSV, JSON, or JSON Lines data from S3, trains the project's six-class TF-IDF/logistic-regression pipeline, and writes model artifacts to S3.
- A SageMaker endpoint serves predictions through an API Gateway `POST /predict` route and an inference Lambda.
- Lambda logs and SageMaker training logs are available in CloudWatch.

The workspace does not include a standalone external data API client. Configure `ApiUrl` with your own HTTPS endpoint. Training records must have `text` and `label` fields and include examples for all six supported labels; the bundled dataset is synthetic demo data. The prediction API is public and unauthenticated by default, so add access controls before using it with private text. See [aws/DEPLOY.md](aws/DEPLOY.md) for prerequisites, exact deployment commands, API usage, and cleanup instructions.

## Team

**CodeVerse**

- Sowmya Ravuri
- Krishika Sandiri
- Sana Shaik
- Riya Chivate

Repository: [rchivate/manipulation-detector](https://github.com/rchivate/manipulation-detector)

For reproducible bugs, open a [GitHub issue](https://github.com/rchivate/manipulation-detector/issues) and include:

- The exact command
- Python and Node.js versions
- Operating system
- Error output
- A non-sensitive input example

## License

The project uses the **MIT License**, a permissive open-source license that allows reuse, modification, and distribution provided the copyright and permission notice are retained.

The complete license text is stored in [LICENSE](/C:/Users/Chiva/OneDrive/Desktop/manipulation-detector/LICENSE):

```text
MIT License

Copyright (c) 2026 Riya Chivate, Sana Shaik, Krishika Sandiri, and Sowmya Ravuri

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

The Kaggle dataset and any external datasets are governed by their own terms. Their licenses do not change because they are used with this project.

## Responsible-use Disclaimer

This project is a synthetic communication-pattern demonstration, not a diagnostic, forensic, clinical, legal, employment, or safety system. A prediction does not establish intent, truth, manipulation, danger, guilt, or psychological state. Influential phrases show statistical associations and are not causal explanations.

Do not use the scores to discipline, diagnose, judge, or make decisions about a person. Avoid private or identifying text unless appropriate consent and safeguards are in place. Review predictions with context and qualified human judgment.
