import csv
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from aws.sagemaker.inference import input_fn, model_fn, output_fn, predict_fn
from aws.sagemaker.train import load_training_rows, train

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEMO_DATA = REPOSITORY_ROOT / "model" / "manipulation_detector" / "data" / "sample.csv"


class SageMakerTrainingTests(unittest.TestCase):
    def test_load_training_rows_accepts_csv_json_and_jsonl(self):
        with tempfile.TemporaryDirectory() as temporary:
            data_dir = Path(temporary)
            with (data_dir / "records.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["text", "label"])
                writer.writeheader()
                writer.writerow({"text": " A message ", "label": "healthy"})
            (data_dir / "records.json").write_text(
                json.dumps({"records": [{"text": "Another message", "label": "healthy"}]}),
                encoding="utf-8",
            )
            (data_dir / "records.jsonl").write_text(
                '{"text":"One more message","label":"healthy"}\n',
                encoding="utf-8",
            )

            texts, labels = load_training_rows(data_dir)

        self.assertEqual(texts, ["A message", "Another message", "One more message"])
        self.assertEqual(labels, ["healthy", "healthy", "healthy"])

    def test_training_artifact_loads_and_serves_a_prediction(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            training_dir = root / "training"
            training_dir.mkdir()
            shutil.copy2(DEMO_DATA, training_dir / "sample.csv")

            report = train(training_dir, root / "model", root / "evaluation")
            model = model_fn(str(root / "model"))
            request = input_fn(
                json.dumps({"text": "I remember our meeting differently. Can we review the notes?"}),
                "application/json",
            )
            prediction = predict_fn(request, model)
            serialized, content_type = output_fn(prediction, "application/json")
            batch_request = input_fn(
                json.dumps(
                    {
                        "records": [
                            {
                                "text": "I remember our meeting differently.",
                                "expected_label": "healthy",
                            }
                        ]
                    }
                ),
                "application/json",
            )
            batch_prediction = predict_fn(batch_request, model)

            self.assertEqual(report["dataset_rows"], 240)
            self.assertEqual(content_type, "application/json")
            self.assertIn(json.loads(serialized)["top_candidate"], report["labels"])
            self.assertEqual(batch_prediction["total"], 1)
            self.assertEqual(batch_prediction["predictions"][0]["expected_label"], "healthy")
            self.assertTrue((root / "model" / "model.joblib").is_file())
            self.assertTrue((root / "evaluation" / "evaluation.json").is_file())

    def test_training_rejects_too_few_rows_for_stratified_holdout(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            training_dir = root / "training"
            training_dir.mkdir()
            records = [
                {"text": f"{label} example {index}", "label": label}
                for label in (
                    "healthy",
                    "gaslighting",
                    "guilt_tripping",
                    "emotional_blackmail",
                    "emotional_pressure",
                    "blame_shifting",
                )
                for index in range(2)
            ]
            (training_dir / "records.json").write_text(
                json.dumps(records), encoding="utf-8"
            )

            with self.assertRaisesRegex(ValueError, "stratified 75/25 split"):
                train(training_dir, root / "model", root / "evaluation")


if __name__ == "__main__":
    unittest.main()
