"""Error analysis: which examples failed, how confidently, and in what pattern.

Aggregate metrics say *that* a model is wrong; this module shows *where*. The
list is sorted by wrong-class confidence, because confidently wrong predictions
are the ones that hurt users and usually point at label noise or a data bug.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import NDArray

from urduclf.langid import detect_language


@dataclass(frozen=True)
class ErrorRow:
    id: str
    text: str
    gold: str
    predicted: str
    confidence: float
    gold_probability: float
    language: str


def find_errors(
    ids: list[str],
    texts: list[str],
    y_true: list[str],
    proba: NDArray[np.float64],
    classes: list[str],
) -> list[ErrorRow]:
    """Misclassified examples, most confident mistakes first."""
    if not (len(ids) == len(texts) == len(y_true) == proba.shape[0]):
        raise ValueError("ids, texts, y_true and proba must have the same length")
    index = {c: i for i, c in enumerate(classes)}
    rows: list[ErrorRow] = []
    for i, gold in enumerate(y_true):
        pred_idx = int(proba[i].argmax())
        if classes[pred_idx] == gold:
            continue
        rows.append(
            ErrorRow(
                id=ids[i],
                text=texts[i],
                gold=gold,
                predicted=classes[pred_idx],
                confidence=float(proba[i, pred_idx]),
                gold_probability=float(proba[i, index[gold]]),
                language=detect_language(texts[i]).language,
            )
        )
    return sorted(rows, key=lambda r: r.confidence, reverse=True)


def top_confusions(rows: list[ErrorRow], limit: int = 5) -> list[tuple[str, str, int]]:
    """Most frequent (gold, predicted) pairs among errors."""
    counts = Counter((r.gold, r.predicted) for r in rows)
    return [(g, p, n) for (g, p), n in counts.most_common(limit)]


def render_markdown(rows: list[ErrorRow], banner: str, limit: int = 30) -> str:
    """Markdown table of errors. Text is escaped so a headline cannot break the table."""
    lines = [f"# Error analysis\n\n> **{banner}**\n", f"{len(rows)} misclassified example(s).\n"]
    if not rows:
        return "\n".join(lines) + "\n"
    lines.append(
        "Most frequent confusions (gold -> predicted): "
        + ", ".join(f"{g} -> {p} ({n})" for g, p, n in top_confusions(rows))
        + "\n"
    )
    lines += [
        "| id | lang | gold | predicted | conf | P(gold) | text |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows[:limit]:
        text = r.text.replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| {r.id} | {r.language} | {r.gold} | {r.predicted} | {r.confidence:.2f} | "
            f"{r.gold_probability:.2f} | {text} |"
        )
    return "\n".join(lines) + "\n"


def as_dicts(rows: list[ErrorRow]) -> list[dict[str, object]]:
    return [asdict(r) for r in rows]
