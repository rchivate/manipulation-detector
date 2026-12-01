# Signal

Signal is the Next.js interface for the local communication-pattern classifier in `../model/manipulation_detector`.

Live static demo: [https://rchivate.github.io/manipulation-detector/](https://rchivate.github.io/manipulation-detector/). GitHub Pages cannot run the Python-backed prediction API, so analysis is available when running the app locally or on a server runtime.

## Features

- Upload or drag-and-drop a CSV
- Enter a custom phrase or short conversation
- Run either file or text analysis
- Download or load the 240-row training dataset
- Download or load a balanced 48-row example dataset
- View predicted labels, top-candidate scores, and all six class scores
- View per-prediction influential phrases
- Open model-wide key features for each supported label
- Review fixed-holdout and repeated cross-validation statistics
- Read a responsible-use disclaimer

The interface uses Next.js 16 and React 19. Its API routes start the Python classifier on a server runtime, so static hosting alone is not sufficient.

## Run locally

From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r model/manipulation_detector/requirements.txt

cd manipulation-detector-website
npm ci
npm run dev
```

Then open [http://localhost:3000](http://localhost:3000).

Set `MODEL_PYTHON` to a custom Python executable when needed:

```powershell
$env:MODEL_PYTHON = "C:\path\to\project\.venv\Scripts\python.exe"
npm run dev
```

The website uses `MODEL_PYTHON`, then `PYTHON`, and finally the `python` command. The Python model directory is resolved relative to the Next.js project.

## Upload format

Upload a UTF-8 CSV with one conversation per row and one of these text columns:

- `text`
- `cleaned_text`
- `conversation_text`

Optional `label` or `manipulation_type` values are copied as `expected_label` for display and are not features. Files are limited to 25 MB and 500 rows.

Example:

```csv
text,label
"I remember differently; can we review the notes?",healthy
"That never happened; you are imagining the conversation.",gaslighting
"After everything I did for you, you owe me this favor.",guilt_tripping
```

## Website prediction details

The custom-text API sends the phrase to the CSV prediction module. It is limited to 10,000 characters and uses a 0.25 uncertainty threshold.

For every prediction, the UI distinguishes:

- **Predicted pattern**: the named label, or `uncertain`
- **Top candidate score**: the strongest six-class model score
- **All model scores**: all six class weights, sorted highest to lowest
- **Influential phrases**: words or word pairs positively associated with that prediction
- **Provided sample label**: the optional label supplied by the user

The bottom **View model statistics and key features** section reports model-wide metrics and strongest positive TF-IDF coefficients by label.

## Dataset examples

The website provides:

- `manipulation-synthetic.csv`: the 240-row model training dataset, with 40 rows per pattern
- `manipulation-sample.csv`: a balanced 48-row upload example, with 8 rows per pattern

Both sample files are synthetic demonstration data. They are not validated psychology datasets.

## Model statistics

On the 240-row fixed synthetic holdout:

- 70.0% accuracy
- 69.1% macro F1
- 60 holdout test rows
- 10 test rows per label

Repeated 5-fold cross-validation over 5 repetitions produced approximately 74.08% accuracy and 73.67% macro F1.

The model uses TF-IDF unigrams/bigrams and balanced logistic regression with `C=1.0`. These metrics describe the synthetic set only.

## Build and lint

```powershell
npm run build
npm run lint
```

## Responsible use and disclaimer

Predictions describe statistical language patterns. They do not establish intent, truth, harm, guilt, or a psychological state. The service is not professional, clinical, legal, or safety advice and must not be used to diagnose or judge a person.
