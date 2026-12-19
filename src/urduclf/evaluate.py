"""Evaluation: macro-F1, per-class scores, confusion matrix, bootstrap CIs, slices.

Design rules that prevent misleading numbers:
* **Macro-F1 is the headline metric** (every class counts equally); accuracy is
  secondary because class imbalance flatters it.
* **Macro-F1 is undefined (reported as ``None``) when fewer than two classes are
  present in the gold labels.** A single-class test set must never score "perfect".
* **Bootstrap CIs are always reported next to the point estimate.** On a 20-item
  toy set they are wide, and that is the honest message.
* **Slices smaller than ``min_slice`` get no CI** and are flagged, not scored
  as if they were reliable.
"""

from __future__ import annotations

from itertools import pairwise
from typing import Any

import numpy as np
from numpy.typing import NDArray

from urduclf.langid import detect_language

IntArray = NDArray[np.int64]
FloatArray = NDArray[np.float64]


def _confusion(y: IntArray, p: IntArray, k: int) -> IntArray:
    flat = np.bincount(y * k + p, minlength=k * k)
    return flat.reshape(k, k).astype(np.int64)


def _prf(cm: IntArray) -> tuple[FloatArray, FloatArray, FloatArray, IntArray]:
    tp = np.diag(cm).astype(np.float64)
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(predicted > 0, tp / predicted, 0.0)
        recall = np.where(support > 0, tp / np.maximum(support, 1), 0.0)
        denom = precision + recall
        f1 = np.where(denom > 0, 2 * precision * recall / denom, 0.0)
    return precision, recall, f1, support


def _macro_f1(cm: IntArray) -> float | None:
    """Mean F1 over classes that occur in the gold labels; None if < 2 such classes."""
    _, _, f1, support = _prf(cm)
    present = support > 0
    if present.sum() < 2:
        return None
    return float(f1[present].mean())


def _accuracy(cm: IntArray) -> float:
    return float(np.trace(cm) / cm.sum())


def expected_calibration_error(proba: FloatArray, y: IntArray, bins: int = 10) -> float:
    """Weighted gap between confidence and accuracy over equal-width confidence bins."""
    conf = proba.max(axis=1)
    correct = (proba.argmax(axis=1) == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for lo, hi in pairwise(edges):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def bootstrap_ci(
    y: IntArray, p: IntArray, k: int, *, n_boot: int, seed: int, alpha: float = 0.05
) -> dict[str, Any]:
    """Percentile bootstrap CIs for macro-F1 and accuracy (resample examples)."""
    rng = np.random.default_rng(seed)
    f1s: list[float] = []
    accs: list[float] = []
    skipped = 0
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), size=len(y))
        cm = _confusion(y[idx], p[idx], k)
        f1 = _macro_f1(cm)
        if f1 is None:
            skipped += 1
            continue
        f1s.append(f1)
        accs.append(_accuracy(cm))
    if not f1s:
        return {"macro_f1": None, "accuracy": None, "n_boot": n_boot, "skipped": skipped}
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {
        "macro_f1": [float(np.percentile(f1s, lo)), float(np.percentile(f1s, hi))],
        "accuracy": [float(np.percentile(accs, lo)), float(np.percentile(accs, hi))],
        "n_boot": n_boot,
        "skipped": skipped,
    }


def evaluate(
    y_true: list[str],
    y_pred: list[str],
    proba: FloatArray,
    classes: list[str],
    texts: list[str],
    *,
    n_boot: int = 1000,
    seed: int = 0,
    min_slice: int = 10,
    threshold: float | None = None,
) -> dict[str, Any]:
    """Compute the full report as a JSON-serialisable dict."""
    n = len(y_true)
    if n == 0:
        raise ValueError("cannot evaluate an empty set")
    if not (n == len(y_pred) == len(texts) == proba.shape[0]):
        raise ValueError("y_true, y_pred, texts and proba must have the same length")
    if proba.shape[1] != len(classes):
        raise ValueError("proba columns must match classes")
    index = {c: i for i, c in enumerate(classes)}
    unknown = (set(y_true) | set(y_pred)) - set(index)
    if unknown:
        raise ValueError(f"labels not in classes: {sorted(unknown)}")
    y = np.array([index[v] for v in y_true], dtype=np.int64)
    p = np.array([index[v] for v in y_pred], dtype=np.int64)
    k = len(classes)
    cm = _confusion(y, p, k)
    precision, recall, f1, support = _prf(cm)
    warnings: list[str] = []
    macro = _macro_f1(cm)
    if macro is None:
        warnings.append("fewer than 2 classes in gold labels: macro-F1 is undefined, not 1.0")
    report: dict[str, Any] = {
        "n": n,
        "macro_f1": macro,
        "accuracy": _accuracy(cm),
        "ci95": bootstrap_ci(y, p, k, n_boot=n_boot, seed=seed),
        "per_class": {
            c: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, c in enumerate(classes)
        },
        "confusion_matrix": {"labels": classes, "rows_are": "gold", "matrix": cm.tolist()},
        "ece": expected_calibration_error(proba, y),
        "slices": _slices(texts, y, p, k, min_slice, n_boot, seed),
        "warnings": warnings,
    }
    if threshold is not None:
        report["abstention"] = _abstention(proba, y, threshold)
    return report


def _slices(
    texts: list[str], y: IntArray, p: IntArray, k: int, min_slice: int, n_boot: int, seed: int
) -> dict[str, Any]:
    """Metrics per detected script/language. Detection is itself a heuristic for Latin text."""
    groups: dict[str, list[int]] = {}
    for i, text in enumerate(texts):
        groups.setdefault(detect_language(text).language, []).append(i)
    out: dict[str, Any] = {}
    for name, idx in sorted(groups.items()):
        sel = np.array(idx)
        cm = _confusion(y[sel], p[sel], k)
        entry: dict[str, Any] = {
            "n": len(idx),
            "accuracy": _accuracy(cm),
            "macro_f1": _macro_f1(cm),
        }
        if len(idx) >= min_slice:
            entry["ci95"] = bootstrap_ci(y[sel], p[sel], k, n_boot=n_boot, seed=seed)
        else:
            entry["note"] = f"n < {min_slice}: too small for a CI; treat as anecdotal"
        out[name] = entry
    return out


def _abstention(proba: FloatArray, y: IntArray, threshold: float) -> dict[str, float]:
    conf = proba.max(axis=1)
    kept = conf >= threshold
    coverage = float(kept.mean())
    acc = float((proba.argmax(axis=1)[kept] == y[kept]).mean()) if kept.any() else float("nan")
    return {"threshold": threshold, "coverage": coverage, "accuracy_on_answered": acc}


def _fmt(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.3f}"


def render_markdown(report: dict[str, Any], banner: str, title: str = "Evaluation") -> str:
    """Human-readable report. The data banner is the first line, always."""
    ci = report["ci95"]
    lines = [f"# {title}", "", f"> **{banner}**", ""]
    lines.append(
        f"- n = {report['n']}, macro-F1 = {_fmt(report['macro_f1'])}, "
        f"accuracy = {_fmt(report['accuracy'])}"
    )
    if ci.get("macro_f1"):
        lines.append(
            f"- 95% bootstrap CI ({ci['n_boot']} resamples): macro-F1 "
            f"[{ci['macro_f1'][0]:.3f}, {ci['macro_f1'][1]:.3f}], accuracy "
            f"[{ci['accuracy'][0]:.3f}, {ci['accuracy'][1]:.3f}]"
        )
    lines.append(f"- expected calibration error (10 bins): {report['ece']:.3f}")
    if "abstention" in report:
        a = report["abstention"]
        lines.append(
            f"- abstention at confidence >= {a['threshold']}: coverage {a['coverage']:.2f}, "
            f"accuracy on answered {_fmt(a['accuracy_on_answered'])}"
        )
    lines += ["", "| class | precision | recall | F1 | support |", "|---|---|---|---|---|"]
    for c, m in report["per_class"].items():
        lines.append(
            f"| {c} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | {m['support']} |"
        )
    cm = report["confusion_matrix"]
    lines += ["", "Confusion matrix (rows = gold, columns = predicted):", ""]
    lines.append("| gold \\ pred | " + " | ".join(cm["labels"]) + " |")
    lines.append("|---" * (len(cm["labels"]) + 1) + "|")
    for label, row in zip(cm["labels"], cm["matrix"], strict=True):
        lines.append(f"| {label} | " + " | ".join(str(v) for v in row) + " |")
    lines += [
        "",
        "Per-script slices (language detected by `urduclf.langid`; Latin split is heuristic):",
        "",
    ]
    lines.append("| slice | n | accuracy | macro-F1 | note |")
    lines.append("|---|---|---|---|---|")
    for name, s in report["slices"].items():
        lines.append(
            f"| {name} | {s['n']} | {s['accuracy']:.3f} | {_fmt(s['macro_f1'])} | "
            f"{s.get('note', '')} |"
        )
    for w in report["warnings"]:
        lines.append(f"\n**Warning:** {w}")
    return "\n".join(lines) + "\n"
