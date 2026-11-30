# Communication Pattern Explorer

## Project Overview
A local NLP demonstration that classifies text into `healthy`, `gaslighting`, `guilt_tripping`, `emotional_blackmail`, `emotional_pressure`, or `blame_shifting`. It predicts language patterns, not intent, truth, or a clinical conclusion.

## Features
- Train a TF-IDF unigram/bigram and balanced logistic regression classifier.
- Stratified train/test evaluation saved as JSON; probability scores and influential n-grams.
- Local FastAPI web page and JSON endpoint; no persistence or external model service.
- Uncertain response when the highest score falls below the configurable threshold.
- CSV batch prediction and model-health output.
- Custom-text support through the Next.js API and FastAPI.
- Model-wide key features and per-prediction influential phrases.

## Dataset
`data/sample.csv` contains **240 synthetic examples**, 40 per class, for a runnable demonstration. It is not a validated psychology dataset. To use a research dataset, obtain it under its own terms, document consent/licensing and provenance, remove personal information, map labels to the six categories, and supply a UTF-8 CSV with `text,label` columns. Keep conversations from the same source/person together when splitting a real dataset to prevent leakage. The included train script makes a stratified random split and should not be used as a final research evaluation on related dialogues.

An additional `data/manipulation-sample.csv` file contains 48 examples, 8 per class, for balanced upload testing. It is also synthetic.

## Model configuration

- TF-IDF unigrams and bigrams
- Sublinear term frequency
- Balanced logistic regression
- `C=1.0`
- Maximum 2,000 iterations
- Fixed random seed 42
- Default uncertainty threshold 0.25

The pipeline intentionally remains linear and interpretable. Trigrams and character n-grams were evaluated but did not provide a better repeated-CV default for this data.

## Model performance

The fixed 75/25 stratified holdout used 180 training rows and 60 test rows:

| Metric | Result |
| --- | ---: |
| Accuracy | 70.0% |
| Macro precision | 69.6% |
| Macro recall | 70.0% |
| Macro F1 | 69.1% |

Repeated 5-fold cross-validation with 5 repetitions produced approximately 74.08% accuracy and 73.67% macro F1.

| Label | Precision | Recall | F1 | Test support |
| --- | ---: | ---: | ---: | ---: |
| `healthy` | 71.4% | 50.0% | 58.8% | 10 |
| `gaslighting` | 63.6% | 70.0% | 66.7% | 10 |
| `guilt_tripping` | 70.0% | 70.0% | 70.0% | 10 |
| `emotional_blackmail` | 83.3% | 100.0% | 90.9% | 10 |
| `emotional_pressure` | 62.5% | 50.0% | 55.6% | 10 |
| `blame_shifting` | 66.7% | 80.0% | 72.7% | 10 |

These results do not establish real-world validity. Metrics and coefficients may change after retraining or dependency updates.

## Installation
Python 3.10+ is recommended. From this directory:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

## How to Run
```bash
python -m src.train
python -m src.predict "I remember our meeting differently. Can we review the notes?"
uvicorn src.app:app --host 127.0.0.1 --port 8000
python -m src.predict "That never happened; you are imagining the meeting." --threshold 0.25
python -m src.web_predict --health
python -m src.web_predict < data/sample.csv
```
Open http://127.0.0.1:8000 . The API accepts `POST /predict` with JSON `{"text":"...","threshold":0.25}`. Interactive API docs: http://127.0.0.1:8000/docs . Use `python -m src.train --data path/to/labeled.csv --output models` for your own dataset. A trained model is generated locally in `models/` and is not bundled. Set `MODEL_PATH` to load a different trained file.

PowerShell CSV input:

```powershell
Get-Content data/sample.csv | python -m src.web_predict
```

## Example Inputs and Outputs
The page includes a clear gaslighting-like example, healthy disagreement, and ambiguous statement. Outputs contain `label`, `top_candidate`, `confidence`, all class `scores`, and `influential_phrases`. Scores depend on training and are not calibrated probabilities of actual manipulation; low-confidence predictions return `uncertain`.

## Model/Prediction Explanation
`DataPreprocessor` validates text, normalizes whitespace, and can tokenize for inspection; the vectorizer handles its own word/ngram tokenization. `ManipulationDetector.load_model()` caches the trained pipeline in an instance. `predict_manipulation()` returns model class scores. `get_prediction_explanation()` reports positively weighted TF-IDF features for the top candidate class. These correlations do not prove why a speaker wrote a message. The web UI is in `src/app.py`.

Output fields include:

- `label`: predicted label or `uncertain`
- `top_candidate`: strongest label regardless of threshold
- `confidence`: strongest class score
- `scores`: all six class scores
- `influential_phrases`: strongest words or word pairs for the text and top candidate
- `notice`: responsible-use limitation

The 0.25 threshold only controls whether `label` is named; it is not a clinical or safety threshold.

## Limitations
Synthetic examples are short and formulaic. The model can miss context, irony, quoting, cultural differences, power dynamics, and repeated patterns across conversations. The labels may overlap; this first version chooses one class. False positives and false negatives are expected. Do not use scores for HR discipline, safety decisions, diagnosis, or judgments about individuals. Avoid entering identifiable private conversations into any deployment without appropriate consent and safeguards. This software is not professional advice.

## Contributors
CodeVerse: Sowmya Ravuri, Krishika Sandiri, Sana Shaik, and Riya Chivate.

## License
MIT; see `LICENSE`. Dataset samples were created for this demonstration. External datasets retain their own licenses.
