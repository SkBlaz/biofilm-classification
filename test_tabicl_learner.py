import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

import tabicl_learner
from feature_ranking_lite import do_classification_simple
from inference import load_models, run_inference
from tabicl_learner import MISSING_VALUE, MicroICSTabICL


class TestTabICLLearner(unittest.TestCase):
    def test_checkpoint_download_is_verified_before_caching(self):
        weights = b"fixture weights"
        digest = hashlib.sha256(weights).hexdigest()
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict("os.environ", {"MICROICS_DATA_ROOT": tmp}),
            patch.object(tabicl_learner, "runtime_available", return_value=True),
            patch.object(tabicl_learner, "CHECKPOINT_SHA256", digest),
            patch.object(tabicl_learner, "urlopen", side_effect=[io.BytesIO(b"invalid"), io.BytesIO(weights)]) as download,
        ):
            with self.assertRaisesRegex(ValueError, "failed SHA-256 verification"):
                tabicl_learner.verified_checkpoint()
            self.assertEqual(list((Path(tmp) / "cache" / "tabicl").iterdir()), [])
            checkpoint = tabicl_learner.verified_checkpoint()
            self.assertEqual(checkpoint.read_bytes(), weights)
            self.assertEqual(tabicl_learner.verified_checkpoint(), checkpoint)
            self.assertEqual(download.call_count, 2)

    def test_reference_model_can_be_serialized_without_runtime_cache(self):
        model = clone(MicroICSTabICL(threads=1)).fit([[np.nan, 3], [np.inf, 4], [-np.inf, 5]], ["a", "b", "c"])
        model._classifier = lambda: None
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.joblib"
            joblib.dump(model, path)
            restored = joblib.load(path)
        self.assertEqual(restored.threads, 1)
        self.assertFalse(hasattr(restored, "_classifier"))
        np.testing.assert_array_equal(restored.reference_, [[MISSING_VALUE, 3], [MISSING_VALUE, 4], [MISSING_VALUE, 5]])
        np.testing.assert_array_equal(restored.labels_, ["a", "b", "c"])
        with self.assertRaisesRegex(ValueError, "expects 2 feature columns"):
            restored.predict_proba([[1]])

    def test_standard_benchmark_and_inference_with_arbitrary_features(self):
        index = ["001", "002", "003", "004", "005", "006"]
        features = pd.DataFrame({"texture": [1, 2, 3, 4, 5, 6], "area": range(6), "intensity": range(6)}, index=index)
        labels = pd.Series(["A", "B", "A", "B", "A", "B"], index=index)
        fold_sizes = []

        def probabilities(model, data):
            self.assertEqual(data.shape[1], 3)
            if len(model.reference_) < len(features):
                fold_sizes.append(len(model.reference_))
                self.assertTrue(set(model.reference_[:, 0]).isdisjoint(data[:, 0]))
            return np.tile([0.75, 0.25], (len(data), 1))

        with tempfile.TemporaryDirectory() as tmp, patch.object(MicroICSTabICL, "predict_proba", probabilities):
            source = Path(tmp) / "datafile.tsv"
            do_classification_simple(features, labels, str(source), learner="tabicl", save_models=True)
            self.assertEqual(fold_sizes, [4, 4, 4])
            report = pd.read_csv(Path(tmp) / "classification_all.tsv", sep="\t")
            self.assertEqual(set(report.component_setting), {"all_columns"})
            models, metadata = load_models(Path(tmp) / "models")
            self.assertEqual(metadata["tabicl"]["feature_names"], list(features))
            self.assertEqual(len(models["tabicl"].reference_), 6)
            query = features.iloc[:2][["area", "intensity", "texture"]].assign(extra=7).rename_axis("sampleName")
            query.to_csv(source, sep="\t")
            self.assertEqual(run_inference(models, metadata, source, tmp, generate_explanations=False), 1)
            result = pd.read_csv(Path(tmp) / "tabicl_predictions.tsv", sep="\t", dtype={"sample_name": str})
            self.assertEqual(result.sample_name.tolist(), ["001", "002"])
            self.assertEqual(result.prediction.tolist(), ["A", "A"])
