"""Classical baseline: TF-IDF (word + character n-grams) + linear classifier.

Why this design:
* **Character n-grams** survive Urdu's spelling and spacing variation and give
  useful signal for Roman Urdu, where there is no standard spelling at all.
* **Word n-grams** add precise lexical evidence for English and clean Urdu.
* **Linear models** (logistic regression / linear SVM) are the strong default
  for sparse text with little data, train in seconds on CPU and are debuggable.
* **Calibration** (sigmoid, internal cross-validation) turns scores into
  probabilities that mean something, which the API needs for abstention.
  A raw LinearSVC has no probabilities at all; logistic regression has them but
  they are not guaranteed to be calibrated for multi-class, regularised fits.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import sklearn
from numpy.typing import NDArray
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from urduclf.data import Example
from urduclf.preprocess import normalize, normalize_for_chars
from urduclf.tokenize import tokenize

log = logging.getLogger(__name__)

ClassifierKind = Literal["logreg", "svm"]
FloatArray = NDArray[np.float64]


class ModelError(RuntimeError):
    """Raised for unusable training input or a model file that fails its integrity check."""


@dataclass(frozen=True)
class ModelConfig:
    """Hyper-parameters. Frozen so a trained model's config cannot drift."""

    classifier: ClassifierKind = "logreg"
    c: float = 10.0
    word_ngrams: tuple[int, int] = (1, 2)
    char_ngrams: tuple[int, int] = (2, 5)
    calibrate: bool = True
    calibration_cv: int = 3
    seed: int = 0


def _features(cfg: ModelConfig) -> FeatureUnion:
    word = TfidfVectorizer(
        preprocessor=normalize,
        tokenizer=tokenize,
        token_pattern=None,
        lowercase=False,  # normalize() already case-folds
        ngram_range=cfg.word_ngrams,
        sublinear_tf=True,
    )
    char = TfidfVectorizer(
        analyzer="char",
        preprocessor=normalize_for_chars,
        lowercase=False,
        ngram_range=cfg.char_ngrams,
        sublinear_tf=True,
    )
    return FeatureUnion([("word", word), ("char", char)])


def effective_calibration_cv(labels: list[str], requested: int) -> int:
    """Largest usable calibration fold count (needs >= 2 members per class)."""
    return min(requested, min(Counter(labels).values()))


def _logreg(c: float) -> LogisticRegression:
    """scikit-learn >= 1.10 renamed ``C`` to ``alpha`` (= 1/C); support both."""
    key = "alpha" if "alpha" in LogisticRegression().get_params() else "C"
    value = 1.0 / c if key == "alpha" else c
    return LogisticRegression(**{key: value}, max_iter=2000, class_weight="balanced")


def build_pipeline(cfg: ModelConfig, y: list[str]) -> Pipeline:
    """Create an unfitted pipeline sized to the label distribution in ``y``."""
    base: Any
    if cfg.classifier == "logreg":
        base = _logreg(cfg.c)
    else:
        base = LinearSVC(C=cfg.c / 10, class_weight="balanced", random_state=cfg.seed)
    cv = effective_calibration_cv(y, cfg.calibration_cv)
    if cfg.calibrate and cv >= 2:
        base = CalibratedClassifierCV(base, method="sigmoid", cv=cv)
    elif cfg.classifier == "svm":
        raise ModelError("svm needs calibration (>= 2 examples per class) to give probabilities")
    elif cfg.calibrate:
        log.warning("too few examples per class to calibrate; using raw logistic probabilities")
    return Pipeline([("features", _features(cfg)), ("clf", base)])


def _xy(examples: list[Example]) -> tuple[list[str], list[str]]:
    if not examples:
        raise ModelError("no training examples")
    texts = [e.text for e in examples]
    labels = [e.label for e in examples]
    if len(set(labels)) < 2:
        raise ModelError("need at least two classes to train a classifier")
    return texts, labels


@dataclass
class TextClassifier:
    """A fitted pipeline plus the metadata needed to audit and reload it."""

    pipeline: Pipeline
    config: ModelConfig
    meta: dict[str, Any]

    @property
    def labels(self) -> list[str]:
        return [str(c) for c in self.pipeline.classes_]

    def predict_proba(self, texts: list[str]) -> FloatArray:
        return np.asarray(self.pipeline.predict_proba(texts), dtype=np.float64)

    def predict(self, texts: list[str]) -> list[str]:
        proba = self.predict_proba(texts)
        labels = self.labels
        return [labels[i] for i in proba.argmax(axis=1)]


def train(
    examples: list[Example], cfg: ModelConfig, dataset: dict[str, Any] | None = None
) -> TextClassifier:
    """Fit on all of ``examples`` (no held-out data is touched here)."""
    texts, labels = _xy(examples)
    pipeline = build_pipeline(cfg, labels)
    pipeline.fit(texts, labels)
    calibration_cv = effective_calibration_cv(labels, cfg.calibration_cv)
    meta = {
        "classifier": cfg.classifier,
        "n_train": len(examples),
        "calibration_cv": calibration_cv if cfg.calibrate and calibration_cv >= 2 else 0,
        "sklearn": sklearn.__version__,
        "dataset": dataset or {},
    }
    return TextClassifier(pipeline, cfg, meta)


def cross_validated_proba(
    examples: list[Example], cfg: ModelConfig, n_splits: int = 5
) -> tuple[list[str], FloatArray, list[str]]:
    """Out-of-fold probabilities: every example is scored by a model that never saw it.

    Returns ``(y_true, proba, classes)``. Stratified folds keep rare classes in
    every fold; the number of folds is capped by the smallest class.
    """
    texts, labels = _xy(examples)
    smallest = min(Counter(labels).values())
    if smallest < 3:
        # 2 folds leave 1 example of that class per training fold, too few to calibrate.
        raise ModelError("every class needs at least 3 examples for cross-validation")
    splits = min(n_splits, smallest)
    # Inner calibration CV must also fit inside the training part of each fold.
    inner = max(2, min(cfg.calibration_cv, smallest - 1))
    fold_cfg = ModelConfig(**{**cfg.__dict__, "calibration_cv": inner})
    pipeline = build_pipeline(fold_cfg, labels)
    skf = StratifiedKFold(n_splits=splits, shuffle=True, random_state=cfg.seed)
    proba = cross_val_predict(pipeline, texts, labels, cv=skf, method="predict_proba")
    classes = sorted(set(labels))
    return labels, np.asarray(proba, dtype=np.float64), classes


# --- persistence -----------------------------------------------------------
def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _meta_path(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".meta.json")


def save_model(model: TextClassifier, path: Path) -> None:
    """Write the model and a sidecar with its SHA-256 (integrity, not authenticity)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": model.pipeline, "config": model.config}, path)
    sidecar = {**model.meta, "sha256": _sha256(path)}
    _meta_path(path).write_text(json.dumps(sidecar, indent=2, ensure_ascii=False), encoding="utf-8")


def load_model(path: Path) -> TextClassifier:
    """Load a model saved by :func:`save_model`, verifying its checksum first.

    joblib files are pickles: loading an attacker-supplied one executes code.
    The checksum catches corruption and accidental swaps, NOT a malicious
    actor who can rewrite both files. Only load models you trained yourself.
    """
    path = Path(path)
    sidecar_path = _meta_path(path)
    if not path.is_file() or not sidecar_path.is_file():
        raise ModelError(f"model or metadata file missing for {path.name}")
    meta = json.loads(sidecar_path.read_text(encoding="utf-8"))
    if meta.get("sha256") != _sha256(path):
        raise ModelError("model checksum mismatch: refusing to load")
    payload = joblib.load(path)
    meta.pop("sha256", None)
    return TextClassifier(payload["pipeline"], payload["config"], meta)
