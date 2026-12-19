import numpy as np
import pytest

from urduclf.data import Example
from urduclf.model import (
    ModelConfig,
    ModelError,
    cross_validated_proba,
    load_model,
    save_model,
    train,
)


@pytest.fixture(scope="module")
def fitted(toy_splits):
    return train(toy_splits["train"], ModelConfig(), {"kind": "toy"})


def test_probabilities_are_valid(fitted, toy_splits):
    texts = [e.text for e in toy_splits["test"]]
    proba = fitted.predict_proba(texts)
    assert proba.shape == (20, 5)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert (proba >= 0).all() and (proba <= 1).all()
    assert fitted.labels == sorted(fitted.labels)


def test_beats_chance_on_toy_smoke(fitted, toy_splits):
    # Smoke test only (20 toy examples); chance is 0.2.
    test = toy_splits["test"]
    preds = fitted.predict([e.text for e in test])
    acc = np.mean([p == e.label for p, e in zip(preds, test, strict=True)])
    assert acc > 0.5


def test_svm_is_calibrated(toy_splits):
    model = train(toy_splits["train"], ModelConfig(classifier="svm"))
    proba = model.predict_proba(["Senate passes bill"])
    assert np.isclose(proba.sum(), 1.0)


def test_spelling_variants_give_same_prediction(fitted):
    a = fitted.predict_proba(["اسٹیٹ بینک نے شرح سود میں کمی کا اعلان کر دیا"])
    b = fitted.predict_proba(["اسٹیٹ بینک نے شرح سود میں کمی کا اعلان کر دیا\u200b"])
    assert np.allclose(a, b)
    ar = fitted.predict_proba(["كرکٹ بورڈ نے نئے کوچ کا اعلان کر دیا"])  # Arabic kaf
    ur = fitted.predict_proba(["کرکٹ بورڈ نے نئے کوچ کا اعلان کر دیا"])
    assert np.allclose(ar, ur)


def test_cross_validation_oof(toy_splits):
    y, proba, classes = cross_validated_proba(toy_splits["train"], ModelConfig(), n_splits=4)
    assert proba.shape == (80, 5) and len(y) == 80 and len(classes) == 5
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_degenerate_inputs_rejected():
    with pytest.raises(ModelError):
        train([], ModelConfig())
    one = [Example(id=str(i), text=f"w{i}", label="sports") for i in range(5)]
    with pytest.raises(ModelError, match="two classes"):
        train(one, ModelConfig())
    tiny = [
        Example(id="a", text="x one", label="sports"),
        Example(id="b", text="y two", label="business"),
    ]
    with pytest.raises(ModelError):
        cross_validated_proba(tiny, ModelConfig())
    with pytest.raises(ModelError, match="svm"):
        train(tiny, ModelConfig(classifier="svm"))


def test_tiny_dataset_falls_back_to_uncalibrated_logreg():
    rows = [
        Example(id=str(i), text=f"{lab} word{i}", label=lab)
        for i, lab in enumerate(["sports", "business"] * 1)
    ]
    model = train(rows, ModelConfig())
    assert model.meta["calibration_cv"] == 0
    assert np.isclose(model.predict_proba(["sports word0"]).sum(), 1.0)


def test_save_load_roundtrip_and_tamper_detection(fitted, tmp_path):
    path = tmp_path / "m.joblib"
    save_model(fitted, path)
    loaded = load_model(path)
    text = ["Oil prices fall as global supply increases"]
    assert np.allclose(loaded.predict_proba(text), fitted.predict_proba(text))
    assert loaded.meta["dataset"] == {"kind": "toy"}
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(ModelError, match="checksum"):
        load_model(path)
    with pytest.raises(ModelError):
        load_model(tmp_path / "missing.joblib")


def test_cv_requires_three_per_class():
    rows = [
        Example(id=f"{lab}{i}", text=f"{lab} story {i}", label=lab)
        for lab in ("sports", "business")
        for i in range(2)
    ]
    with pytest.raises(ModelError, match="at least 3"):
        cross_validated_proba(rows, ModelConfig())
