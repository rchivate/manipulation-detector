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

> [!IMPORTANT]
> This is a synthetic demonstration, not a clinical or forensic tool. Predictions describe statistical language patterns and cannot establish intent, truth, danger, or a person's psychological state. Do not use them for diagnosis, employment decisions, discipline, or safety decisions.

## Table of Contents

- [Quick Start](#quick-start)
- [Choose an Interface](#choose-an-interface)
- [CSV Format](#csv-format)
- [Model Training](#model-training)
- [Prediction Output](#prediction-output)
- [Configuration](#configuration)
- [Project Structure](#project-structure)
- [Dataset and Research Limitations](#dataset-and-research-limitations)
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
|   |-- data/sample.csv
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

The bundled dataset contains 48 synthetic examples: eight examples for each of the six labels. It is intended to demonstrate the pipeline, not to validate real-world manipulation detection.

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

The Next.js prediction routes start a local Python process, so they require a server runtime. Static hosting cannot execute `app/api/predict/route.ts` or `app/api/sample-data/route.ts`. Deploy the website to a Python-and-Node-capable server or adapt it to a separately hosted model API.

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

The source code is released under the [MIT License](LICENSE).

The Kaggle dataset and any external datasets are governed by their own terms. Their licenses do not change because they are used with this project.
