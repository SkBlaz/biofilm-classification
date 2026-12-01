"""CPU TabICLv2 adapter for MicroICS feature tables."""

import hashlib
import logging
import os
import shutil
import tempfile
from http.client import HTTPException
from importlib.util import find_spec
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

LEARNER = "tabicl"
CHECKPOINT_REPO = "jingang/TabICL"
CHECKPOINT_REVISION = "d700cf089377a49ad3cf4d74e3e151c84dfe28b8"
CHECKPOINT_NAME = "tabicl-classifier-v2-20260212.ckpt"
CHECKPOINT_SHA256 = "bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0"
MISSING_VALUE = -666
LOGGER = logging.getLogger(__name__)


def runtime_available():
    return find_spec("tabicl") is not None and find_spec("torch") is not None


def checkpoint_matches(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == CHECKPOINT_SHA256


def verified_checkpoint():
    if not runtime_available():
        raise ValueError("TabICLv2 requires the TabICL CPU runtime. Use the standard MicroICS Docker image.")

    data_root = os.getenv("MICROICS_DATA_ROOT")
    platform_cache = Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache"))
    cache = Path(data_root) / "cache" if data_root else platform_cache / "microics"
    path = cache / "tabicl" / CHECKPOINT_NAME
    if path.is_file() and checkpoint_matches(path):
        return path

    LOGGER.info("Downloading TabICLv2 weights (110 MB)")
    url = f"https://huggingface.co/{CHECKPOINT_REPO}/resolve/{CHECKPOINT_REVISION}/{CHECKPOINT_NAME}"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    pending = Path(temporary.name)
    try:
        with temporary, urlopen(url, timeout=60) as response:
            shutil.copyfileobj(response, temporary)
        if not checkpoint_matches(pending):
            raise ValueError("The TabICLv2 checkpoint failed SHA-256 verification")
        pending.replace(path)
    except (OSError, HTTPException) as exc:
        raise RuntimeError("Could not download TabICLv2 weights. Check the container's internet access and retry.") from exc
    finally:
        pending.unlink(missing_ok=True)
    return path


def numeric_features(frame):
    return frame.replace(r"^\s*$", np.nan, regex=True).apply(pd.to_numeric)


def fill_missing(values):
    return np.nan_to_num(np.asarray(values, dtype=np.float32), nan=MISSING_VALUE, posinf=MISSING_VALUE, neginf=MISSING_VALUE)


class MicroICSTabICL(ClassifierMixin, BaseEstimator):
    """Keep the labelled reference table and rebuild the CPU cache on demand."""

    def __init__(self, threads=2):
        self.threads = threads

    def fit(self, X, y):
        self.reference_, y = check_X_y(fill_missing(X), y)
        self.n_features_in_ = self.reference_.shape[1]
        self.labels_ = y.copy()
        self.classes_ = np.unique(y)
        self.__dict__.pop("_classifier", None)
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "reference_")
        X = check_array(fill_missing(X))
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"TabICLv2 expects {self.n_features_in_} feature columns, got {X.shape[1]}")
        if not hasattr(self, "_classifier"):
            checkpoint = verified_checkpoint()
            import torch
            from tabicl import TabICLClassifier

            torch.set_num_threads(self.threads)
            self._classifier = TabICLClassifier(
                n_estimators=2,
                device="cpu",
                kv_cache=len(self.classes_) <= 10,
                use_amp=False,
                use_fa3=False,
                allow_auto_download=False,
                model_path=str(checkpoint),
                random_state=123,
                n_jobs=self.threads,
            ).fit(self.reference_, self.labels_)
        return np.concatenate([self._classifier.predict_proba(X[start : start + 128]) for start in range(0, len(X), 128)])

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

    def __getstate__(self):
        state = super().__getstate__()
        state.pop("_classifier", None)
        return state
