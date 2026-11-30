"""Core text preprocessing and manipulation-pattern model helpers.

This module defines the supported labels, constructs the scikit-learn
TF-IDF/logistic-regression pipeline, and loads or queries a trained model.
It is intentionally small so that a person training or debugging the project
can follow the complete prediction path.
"""

import re
from pathlib import Path
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

LABELS = [
    'healthy',
    'gaslighting',
    'guilt_tripping',
    'emotional_blackmail',
    'emotional_pressure',
    'blame_shifting',
]


class DataPreprocessor:
    """Clean short text inputs and expose a simple inspection tokenizer.

    The TF-IDF pipeline performs its own tokenization during training and
    prediction. ``tokenize`` is therefore primarily useful for debugging and
    demonstrations, rather than as input to the model.
    """

    def clean(self, text: str) -> str:
        """Validate text and collapse repeated whitespace.

        Args:
            text: Message text to validate and normalize.

        Returns:
            The original wording with surrounding and repeated whitespace
            replaced by a single space.

        Raises:
            ValueError: If ``text`` is not a string or contains no content.
        """
        if not isinstance(text, str) or not text.strip():
            raise ValueError('Provide nonempty text.')
        return re.sub(r'\s+', ' ', text).strip()

    def tokenize(self, text: str) -> list[str]:
        """Return lowercase word tokens for inspection.

        Args:
            text: Text to clean and split into words.

        Returns:
            A list of lowercase alphanumeric or apostrophe-containing words.
        """
        return re.findall(r"\b[\w']+\b", self.clean(text).lower())


def build_model() -> Pipeline:
    """Create an unfitted scikit-learn classification pipeline.

    The TF-IDF stage learns word and adjacent-word features. Sublinear term
    frequency and balanced logistic-regression class weights help the small
    synthetic dataset avoid overemphasizing frequent words or large classes.

    Returns:
        An unfitted pipeline ready to be passed to ``Pipeline.fit``.
    """
    return Pipeline([
        ('tfidf', TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=1,
            sublinear_tf=True,
        )),
        ('classifier', LogisticRegression(
            C=1.0,
            max_iter=2000,
            class_weight='balanced',
            random_state=42,
        )),
    ])


class ManipulationDetector:
    """Load a pipeline once and produce text predictions and explanations."""

    def __init__(self, model_path: str | Path = 'models/model.joblib'):
        """Initialize the detector without deserializing the model.

        Args:
            model_path: Location of a trusted Joblib-serialized pipeline.

        Note:
            Loading Joblib files executes Python object deserialization. Only
            load model files from sources you trust.
        """
        self.model_path = Path(model_path)
        self.preprocessor = DataPreprocessor()
        self.model = None

    def load_model(self):
        """Load and cache the pipeline.

        Returns:
            The fitted scikit-learn pipeline.

        Raises:
            FileNotFoundError: If the model file has not been trained.
        """
        if self.model is None:
            if not self.model_path.is_file():
                raise FileNotFoundError(f'Model missing: {self.model_path}. Run: python -m src.train')
            self.model = joblib.load(self.model_path)
        return self.model

    def get_prediction_explanation(self, text: str, label: str, limit: int = 5) -> list[dict]:
        """Return the strongest positively weighted features for a class.

        Args:
            text: Clean text to transform with the fitted TF-IDF vectorizer.
            label: One of the class labels represented by the classifier.
            limit: Maximum number of phrases to return.

        Returns:
            Dictionaries containing a phrase and its linear-model contribution.

        Raises:
            ValueError: If ``label`` is not represented by the fitted classifier.

        The returned weights are statistical associations, not proof of intent,
        causation, or why a person used particular words.
        """
        model = self.load_model()
        vectorizer, classifier = model.named_steps['tfidf'], model.named_steps['classifier']
        row = vectorizer.transform([text]).tocoo()
        class_index = list(classifier.classes_).index(label)
        weights = classifier.coef_[class_index]
        terms = vectorizer.get_feature_names_out()
        candidates = [(terms[col], float(value * weights[col])) for col, value in zip(row.col, row.data) if value * weights[col] > 0]
        candidates.sort(key=lambda item: item[1], reverse=True)
        return [{'phrase': phrase, 'contribution': round(score, 4)} for phrase, score in candidates[:limit]]

    def predict_manipulation(self, text: str, threshold: float = 0.25) -> dict:
        """Classify text and report the strongest language-pattern candidates.

        Args:
            text: Message text to classify.
            threshold: Minimum strongest probability required for a named label.

        Returns:
            A dictionary containing the label, top candidate, confidence,
            per-class scores, influential phrases, and a use-limitation notice.

        Raises:
            ValueError: If text is empty or threshold is outside ``[0, 1]``.
            FileNotFoundError: If no trusted trained model exists.

        Scores are model outputs, not calibrated probabilities of real-world
        manipulation or intent. The default threshold is a demo setting.
        """
        if not 0 <= threshold <= 1:
            raise ValueError('threshold must be between 0 and 1')
        clean = self.preprocessor.clean(text)
        model = self.load_model()
        probabilities = model.predict_proba([clean])[0]
        classes = model.named_steps['classifier'].classes_
        best = int(np.argmax(probabilities))
        label = str(classes[best]) if probabilities[best] >= threshold else 'uncertain'
        return {'label': label, 'top_candidate': str(classes[best]),
                'confidence': round(float(probabilities[best]), 4),
                'scores': {str(k): round(float(v), 4) for k, v in zip(classes, probabilities)},
                'influential_phrases': self.get_prediction_explanation(clean, str(classes[best])),
                'notice': 'Pattern classification only; context and intent cannot be established from text alone. Not professional advice.'}
