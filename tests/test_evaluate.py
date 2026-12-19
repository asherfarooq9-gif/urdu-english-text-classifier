import numpy as np
import pytest

from urduclf.errors import find_errors, top_confusions
from urduclf.errors import render_markdown as render_errors
from urduclf.evaluate import evaluate, expected_calibration_error, render_markdown

CLASSES = ["a", "b", "c"]


def onehot(labels):
    proba = np.full((len(labels), 3), 0.05)
    for i, label in enumerate(labels):
        proba[i, CLASSES.index(label)] = 0.9
    return proba


def test_perfect_predictions_known_values():
    y = ["a", "b", "c", "a", "b", "c"]
    r = evaluate(y, y, onehot(y), CLASSES, ["x"] * 6, n_boot=50)
    assert r["macro_f1"] == 1.0 and r["accuracy"] == 1.0
    assert r["confusion_matrix"]["matrix"] == [[2, 0, 0], [0, 2, 0], [0, 0, 2]]


def test_hand_computed_scores():
    y = ["a", "a", "a", "b", "b", "c"]
    p = ["a", "a", "b", "b", "b", "a"]
    r = evaluate(y, p, onehot(p), CLASSES, ["x"] * 6, n_boot=50)
    a = r["per_class"]["a"]
    assert a["precision"] == pytest.approx(2 / 3) and a["recall"] == pytest.approx(2 / 3)
    b = r["per_class"]["b"]
    assert b["precision"] == pytest.approx(2 / 3) and b["recall"] == 1.0
    c = r["per_class"]["c"]
    assert c["precision"] == 0.0 and c["recall"] == 0.0 and c["f1"] == 0.0
    assert r["macro_f1"] == pytest.approx((2 / 3 + 0.8 + 0.0) / 3)


def test_single_class_gold_is_not_perfect():
    r = evaluate(["a"] * 4, ["a"] * 4, onehot(["a"] * 4), CLASSES, ["x"] * 4, n_boot=20)
    assert r["macro_f1"] is None
    assert r["ci95"]["macro_f1"] is None
    assert r["warnings"]


def test_empty_and_mismatched_inputs():
    with pytest.raises(ValueError, match="empty"):
        evaluate([], [], np.zeros((0, 3)), CLASSES, [])
    with pytest.raises(ValueError, match="same length"):
        evaluate(["a"], ["a", "b"], onehot(["a"]), CLASSES, ["x"])
    with pytest.raises(ValueError, match="not in classes"):
        evaluate(["z"], ["a"], onehot(["a"]), CLASSES, ["x"])


def test_bootstrap_is_seeded_and_brackets_estimate():
    rng = np.random.default_rng(1)
    y = list(rng.choice(CLASSES, 60))
    p = [v if rng.random() < 0.7 else "a" for v in y]
    r1 = evaluate(y, p, onehot(p), CLASSES, ["x"] * 60, n_boot=200, seed=3)
    r2 = evaluate(y, p, onehot(p), CLASSES, ["x"] * 60, n_boot=200, seed=3)
    assert r1["ci95"] == r2["ci95"]
    lo, hi = r1["ci95"]["macro_f1"]
    assert lo <= r1["macro_f1"] <= hi


def test_small_slices_flagged_and_script_split():
    texts = ["پاکستان کی ٹیم"] * 3 + ["Pakistan win the final"] * 3
    y = ["a", "b", "c"] * 2
    r = evaluate(y, y, onehot(y), CLASSES, texts, n_boot=20, min_slice=10)
    assert set(r["slices"]) == {"urdu", "english"}
    assert "too small" in r["slices"]["urdu"]["note"]
    assert "ci95" not in r["slices"]["urdu"]


def test_ece_perfectly_calibrated_vs_overconfident():
    y = np.array([0, 0, 0, 0])
    over = np.tile([0.99, 0.005, 0.005], (4, 1))
    over[2:, :] = [0.005, 0.99, 0.005]  # confidently wrong on half
    assert expected_calibration_error(over, y) == pytest.approx(0.49, abs=0.01)
    assert expected_calibration_error(np.tile([1.0, 0, 0], (4, 1)), y) == 0.0


def test_abstention_and_markdown():
    y = ["a", "b"]
    proba = np.array([[0.9, 0.05, 0.05], [0.4, 0.35, 0.25]])
    r = evaluate(y, ["a", "a"], proba, CLASSES, ["x", "y"], n_boot=20, threshold=0.5)
    assert r["abstention"]["coverage"] == 0.5
    md = render_markdown(r, "TOY DATA: smoke test only, NOT a benchmark.")
    assert md.splitlines()[2].startswith("> **TOY DATA")
    assert "| a |" in md


def test_error_analysis_sorted_by_confidence():
    proba = np.array([[0.6, 0.3, 0.1], [0.95, 0.03, 0.02], [0.1, 0.8, 0.1]])
    rows = find_errors(["1", "2", "3"], ["t|1", "t2", "t3"], ["b", "b", "b"], proba, CLASSES)
    assert [r.id for r in rows] == ["2", "1"]
    assert rows[0].gold_probability == pytest.approx(0.03)
    assert top_confusions(rows) == [("b", "a", 2)]
    md = render_errors(rows, "banner")
    assert "t\\|1" in md and "banner" in md
    assert "0 misclassified" in render_errors([], "banner")
    with pytest.raises(ValueError):
        find_errors(["1"], [], ["b"], proba, CLASSES)
