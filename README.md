# manipulation-detector
Group Name: CodeVerse
Group Members: Sowmya Ravuri, Krishika Sandiri, Sana Shaik, Riya Chivate
Github Repository: https://github.com/rchivate/manipulation-detector.git

README​​

Project Description
Our project will aim at detecting psychological manipulations during communications through machine learning. The objective is to develop a system that can identify instances where manipulations are used in communications such as gaslighting, guilt-tripping or emotional manipulation.
This project aims to help people recognize psychological manipulations in their daily communications in different contexts like relationships, friendships, families, and workplaces

 Description of Dataset
We have used Psychological Manipulation Conversations Dataset on Kaggle.
Dataset URL: https://www.kaggle.com/datasets/tatheerabbas/psychological-manipulation-conversations-dataset
This dataset comprises 10,000 conversations where some of them contain manipulation, and the rest are normal. Different kinds of manipulation, conversation settings, and labels to indicate the presence of manipulation are included in this dataset.
We performed preprocessing on this dataset by concatenating the messages into complete conversations, removing any extra spaces, missing values, and duplicates. We also did data exploration using graphs to understand various manipulations and settings of the conversation. 

What Our Model Does
Our model was developed to receive a conversation as an input and determine whether there is any psychological manipulation.
In other words, the user can provide a conversation between two persons, and the model will process the data and determine whether it is manipulative.
The next step in our work is to refine the model to make it capable of determining the type of manipulation, for example, gaslighting or guilt-tripping.
The idea is to provide understandable results to help people see potential manipulation in conversations.
Features
Six classes: healthy, gaslighting, guilt_tripping,   emotional_blackmail, emotional_pressure, and blame_shifting.
TF-IDF word and word-pair features with logistic regression.
Per-class scores, influential phrases, and an uncertain result when the   highest score is below a configurable threshold (default 0.25).
Command-line training and prediction, a local FastAPI interface, and a Next.js CSV upload interface.
Installation
Use Python 3.10 or newer. Run these commands from a terminal:
git clone https://github.com/rchivate/manipulation-detector.git
cd manipulation-detector
python3 -m venv .venv
Activate the environment on macOS or Linux:
source .venv/bin/activate
On Windows PowerShell, use .venv\Scripts\Activate.ps1 instead. Then install the required libraries:
python -m pip install -r model/manipulation_detector/requirements.txt
Required packages are scikit-learn, numpy, joblib, fastapi, and uvicorn. Version ranges are recorded in the requirements file. The separate analysis scripts also need pandas and matplotlib; install them only if running those scripts with python -m pip install pandas matplotlib.
Get Started with a Small Training Demo
With the environment active, run these commands from the repository root:
python bin/train_demo.py
python bin/predict_demo.py "If you refuse, I will tell everyone your secret."
The training script prints the artifact paths and macro F1. Open model/manipulation_detector/models/evaluation.json for precision, recall, F1, and the confusion matrix. The prediction command returns JSON containing label, top_candidate, confidence, scores, and influential_phrases.
Example result for the sentence above:
{
 "label": "emotional_blackmail",
 "confidence": 0.3432
}
This is an abbreviated illustrative output from the synthetic demo. The sentence is part of the sample dataset, so this is not an independent test. Scores can vary by dependency version and are not calibrated probabilities of real-world manipulation. Also try healthy disagreement and ambiguous language; inspect errors rather than assuming all examples will be correct.
Run the Local Interface and API
From the repository root with the environment active:
cd model/manipulation_detector
python -m uvicorn src.app:app --host 127.0.0.1 --port 8000
Open http://127.0.0.1:8000 for the text interface or http://127.0.0.1:8000/docs for API documentation. POST /predict accepts:
{"text": "I hear your concern and want to understand it better.", "threshold": 0.25}
For CSV prediction without the website, run from the model directory:
python -m src.web_predict --health
python -m src.web_predict < data/sample.csv
CSV input needs a text, cleaned_text, or conversation_text column and 1 to 500 nonempty rows. web_predict automatically trains the synthetic demo if its model artifact is missing. The single-text API requires training first.
The Next.js website in manipulation-detector-website/ requires a Node.js runtime compatible with its package.json. Its current prediction route launches Python on the server using MODEL_PYTHON (or PYTHON or python). It needs the model directory and Python libraries on that server. The current output: 'export' configuration and GitHub Pages workflow do not support this server route. Use the local FastAPI demo above for this assignment; a production website needs server hosting and a revised deployment configuration.
Model and Function Documentation
See docs/API.md for function signatures, inputs, outputs, validation, explanation behavior, and usage examples. Example entry points are bin/train_demo.py and bin/predict_demo.py.
Limitations and Responsible Use
The current classifier chooses one class even though patterns may overlap. It can misread sarcasm, quotations, cultural differences, and ordinary conflict. Word contributions show statistical associations, not proof of intent. The 0.25 uncertainty threshold is a demo setting, not a validated safety threshold. Do not use this prototype for clinical conclusions or employment decisions. Use consented or synthetic text and remove identifying details before sharing.
Contributors and Contact Information
Group name: CodeVerse
Students: Sowmya Ravuri, Krishika Sandiri, Sana Shaik, Riya Chivate
For installation questions and reproducible bugs, open a GitHub issue. Include the command, Python version, and error message; do not include private conversations. If issues are unavailable, contact the project team through the course communication channel. Team member emails: sravuri1@charlotte.edu, ksandiri@charlotte.edu, sshaik10@charlotte.edu, rchivate@charlotte.edu. 
License
The software is released under the MIT License. External datasets retain their own terms; the software license does not grant rights to third-party conversation data.
Major Function Documentation
All commands below assume the Python requirements are installed. Unless stated otherwise, Python examples run from model/manipulation_detector/.
DataPreprocessor.clean
DataPreprocessor.clean(text: str) -> str in src/model.py validates that input is a nonempty string, collapses repeated whitespace, and trims the ends. It preserves wording and punctuation. Invalid input raises ValueError.
from src.model import DataPreprocessor
clean = DataPreprocessor().clean("  Please   hear me out.  ")
# "Please hear me out."
DataPreprocessor.tokenize
DataPreprocessor.tokenize(text: str) -> list[str] returns lowercase word tokens for inspection. It calls clean first. The model pipeline uses the TF-IDF vectorizer's own tokenization, not this helper.
build_model
build_model() -> Pipeline in src/model.py creates an unfitted scikit-learn pipeline. TF-IDF uses unigrams and bigrams with sublinear term frequency. Logistic regression uses balanced class weights, max_iter=2000, and random_state=42. It learns only from text features; labels are targets.
train
train(data_path: Path, output_dir: Path, test_size: float = 0.25) in src/train.py reads a UTF-8 CSV with text,label, validates labels against LABELS, rejects duplicate cleaned texts, and requires all six classes with at least two examples each. It makes a stratified split with seed 42, fits the pipeline, evaluates the test set, and saves model.joblib and evaluation.json. It prints a summary and returns None.
from pathlib import Path
from src.train import train
train(Path("data/sample.csv"), Path("models"))
Do not use related conversations across train and test sets in a real study. The current random split has no conversation or person grouping. Custom data must use the supported labels and enough rows for the stratified split.
ManipulationDetector.load_model
ManipulationDetector(model_path="models/model.joblib") stores a model path. load_model() -> Pipeline loads the artifact once per detector instance and caches it. A missing artifact raises FileNotFoundError with a training hint. Load only trusted joblib files because deserialization can execute code.
ManipulationDetector.predict_manipulation
predict_manipulation(text: str, threshold: float = 0.25) -> dict cleans text, loads the model, and computes class scores. It returns label, top_candidate, confidence, scores, influential_phrases, and notice. The label becomes uncertain when the maximum score is below the threshold. The threshold must be between zero and one; invalid values raise ValueError.
from src.model import ManipulationDetector
detector = ManipulationDetector()
result = detector.predict_manipulation(
   "If you refuse, I will tell everyone your secret."
)
print(result["label"])
ManipulationDetector.get_prediction_explanation
get_prediction_explanation(text, label, limit=5) -> list[dict] multiplies nonzero TF-IDF feature values by the coefficients for the selected class, keeps positive contributions, and returns the strongest phrases and weights. The label must exist in the fitted model. Contributions are feature weights, not causal evidence, exact character spans, or calibrated confidence scores.
get_detector and predict_csv
get_detector() -> ManipulationDetector in src/web_predict.py uses the MODEL_PATH environment variable if set; otherwise it uses the model's local models/model.joblib. If missing, it trains data/sample.csv in the artifact's parent directory before creating the detector.
predict_csv(contents: str) -> dict reads a CSV string, handles a UTF-8 BOM, and selects the first available text column in this order: text, cleaned_text, conversation_text. It requires 1 to 500 rows and rejects empty text. It returns total, per-label summary, and predictions with row numbers, input text, scores, and explanations. If label or manipulation_type is present, its value is copied to expected_label for display only; it is not a prediction feature. Input errors raise ValueError.
Interface Entry Points
src/train.py: --data and --output options for training.
src/predict.py: text plus optional --model and --threshold arguments.
src/web_predict.py: reads CSV from stdin; --health checks model readiness.
src/app.py: GET / serves the text interface; POST /predict accepts JSON   with text (1 to 10,000 characters) and threshold (0 to 1). Whitespace-only   text is rejected. Validation can return 422; input/model errors return 400/503.
app/api/predict/route.ts in the website: validates a CSV upload, then spawns   Python to run src.web_predict. This requires a server runtime, not static hosting.
Example Scripts in Bin
bin/train_demo.py and bin/predict_demo.py locate the model directory using their own file paths and invoke the existing module with the active Python interpreter. Additional arguments are forwarded. They fail with a nonzero exit if the underlying command fails. Relative forwarded paths are interpreted inside model/manipulation_detector/.
From the repository root:
python bin/train_demo.py
python bin/predict_demo.py "I made a mistake and I am sorry." --threshold 0.25
Repository Example Scripts
Place these two scripts in a bin folder at the repository root. They invoke the existing modules with the active Python interpreter, so they reuse the model code without duplicating it. Both scripts have been checked by running the small training demo and a prediction.
bin train_demo.py
"""Train the small synthetic demo from any working directory.
Run with the Python environment containing the project's requirements:
   python bin/train_demo.py
Arguments such as --data and --output are forwarded to src.train. Relative
argument paths are resolved inside model/manipulation_detector.
"""
from pathlib import Path
import subprocess
import sys
def main() -> None:
   """Locate the model project and run its existing training entry point."""
   model_root = Path(__file__).resolve().parents[1] / "model" / "manipulation_detector"
   subprocess.run(
       [sys.executable, "-m", "src.train", *sys.argv[1:]],
       cwd=model_root,
       check=True,
   )
if __name__ == "__main__":
   main()
bin predict_demo.py
"""Run one text prediction using the model trained by train_demo.py.
Example:
   python bin/predict_demo.py "If you refuse, I will tell everyone your secret."
Additional options such as --threshold are forwarded to src.predict.
"""
from pathlib import Path
import subprocess
import sys
def main() -> None:
   """Use the active Python environment to invoke the prediction command."""
   model_root = Path(__file__).resolve().parents[1] / "model" / "manipulation_detector"
   subprocess.run(
       [sys.executable, "-m", "src.predict", *sys.argv[1:]],
       cwd=model_root,
       check=True,
   )
if __name__ == "__main__":
   main()

