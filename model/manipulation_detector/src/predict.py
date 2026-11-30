"""Command-line interface for one-text model inference.

Example:
    ``python -m src.predict "I made a mistake and I am sorry."``
"""

import argparse
import json
from .model import ManipulationDetector

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Classify one message using the local trained model.',
    )
    parser.add_argument('text', help='Message text to classify.')
    parser.add_argument(
        '--model',
        default='models/model.joblib',
        help='Path to a trusted Joblib model artifact.',
    )
    parser.add_argument(
        '--threshold',
        type=float,
        default=0.25,
        help='Minimum strongest score before the label is named (0 to 1).',
    )
    args = parser.parse_args()
    print(json.dumps(ManipulationDetector(args.model).predict_manipulation(args.text, args.threshold), indent=2))
