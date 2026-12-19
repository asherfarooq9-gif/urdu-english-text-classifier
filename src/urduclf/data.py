"""Dataset schema, safe JSONL loading and dataset validation.

Schema (one JSON object per line, UTF-8)::

    {"id": "unique-string", "text": "headline", "label": "politics"}

Optional sidecar ``meta.json`` in the dataset directory describes provenance
(``kind``: ``toy`` | ``real``, ``name``, ``license``). Reports quote it so a toy
smoke test can never be mistaken for a benchmark.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from urduclf.labels import LABELS
from urduclf.preprocess import normalize
from urduclf.tokenize import split_words

MAX_FILE_BYTES = 50 * 1024 * 1024
MAX_TEXT_CHARS = 2000
MAX_ID_CHARS = 128
SPLIT_FILES = ("train", "dev", "test")


class DataError(ValueError):
    """Raised when a dataset file is unreadable or malformed."""


class Example(BaseModel):
    """One labelled headline."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1, max_length=MAX_ID_CHARS)
    text: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)
    label: str


class DatasetMeta(BaseModel):
    """Provenance sidecar. ``kind`` drives the warning banner in every report."""

    model_config = ConfigDict(extra="ignore")

    name: str = "unnamed"
    kind: Literal["toy", "real", "unspecified"] = "unspecified"
    note: str = ""
    license: str = ""


def load_meta(directory: Path) -> DatasetMeta:
    path = directory / "meta.json"
    if not path.is_file():
        return DatasetMeta()
    try:
        return DatasetMeta.model_validate_json(path.read_bytes())
    except ValidationError as exc:
        raise DataError(f"invalid {path.name}: {exc.error_count()} error(s)") from exc


def banner(meta: DatasetMeta) -> str:
    """One-line honesty banner for reports."""
    if meta.kind == "toy":
        return f"TOY DATA ({meta.name}): smoke test only, NOT a benchmark."
    if meta.kind == "real":
        return f"dataset: {meta.name} (declared real; license: {meta.license or 'NOT RECORDED'})"
    return f"dataset: {meta.name} (provenance unspecified: add meta.json)"


def load_jsonl(path: Path, *, labels: tuple[str, ...] = LABELS) -> list[Example]:
    """Load and validate a JSONL file. Never executes or evals content.

    Raises :class:`DataError` with the line number on the first problem, so a
    bad export fails loudly instead of silently training on partial data.
    """
    path = Path(path)
    if not path.is_file():
        raise DataError(f"not a file: {path.name}")
    if path.stat().st_size > MAX_FILE_BYTES:
        raise DataError(f"{path.name} exceeds {MAX_FILE_BYTES} bytes")
    examples: list[Example] = []
    try:
        lines = path.read_text(encoding="utf-8", errors="strict").split(
            "\n"
        )  # not splitlines(): U+2028 may occur inside text
    except UnicodeDecodeError as exc:
        raise DataError(f"{path.name}: not valid UTF-8") from exc
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            example = Example.model_validate(json.loads(line))
        except (json.JSONDecodeError, ValidationError) as exc:
            raise DataError(f"{path.name}:{number}: invalid record ({type(exc).__name__})") from exc
        if example.label not in labels:
            raise DataError(f"{path.name}:{number}: unknown label {example.label!r}")
        if not normalize(example.text):
            raise DataError(f"{path.name}:{number}: text empty after normalisation")
        examples.append(example)
    if not examples:
        raise DataError(f"{path.name}: no examples")
    return examples


def load_splits(directory: Path) -> dict[str, list[Example]]:
    """Load every ``train/dev/test.jsonl`` present in ``directory``."""
    directory = Path(directory)
    splits = {
        name: load_jsonl(directory / f"{name}.jsonl")
        for name in SPLIT_FILES
        if (directory / f"{name}.jsonl").is_file()
    }
    if "train" not in splits:
        raise DataError(f"{directory.name}: train.jsonl is required")
    return splits


@dataclass
class ValidationReport:
    """Findings of :func:`validate_splits`. ``errors`` fail the CLI; ``warnings`` do not."""

    counts: dict[str, int] = field(default_factory=dict)
    class_balance: dict[str, dict[str, int]] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def _bag_key(text: str) -> tuple[str, ...]:
    """Order-insensitive fingerprint: catches re-ordered / re-punctuated duplicates."""
    return tuple(sorted(split_words(normalize(text))))


def validate_splits(
    splits: dict[str, list[Example]],
    *,
    labels: tuple[str, ...] = LABELS,
    min_per_class: int = 3,
    imbalance_ratio: float = 5.0,
) -> ValidationReport:
    """Check ids, duplicates (also across splits = leakage) and class balance."""
    report = ValidationReport()
    seen_ids: dict[str, str] = {}
    seen_text: dict[str, list[str]] = defaultdict(list)
    seen_bag: dict[tuple[str, ...], set[tuple[str, str]]] = defaultdict(set)
    for split, examples in splits.items():
        report.counts[split] = len(examples)
        counter = Counter(e.label for e in examples)
        report.class_balance[split] = {label: counter.get(label, 0) for label in labels}
        for e in examples:
            if e.id in seen_ids:
                report.errors.append(f"duplicate id {e.id!r} in {split} and {seen_ids[e.id]}")
            seen_ids[e.id] = split
            seen_text[normalize(e.text)].append(split)
            seen_bag[_bag_key(e.text)].add((split, normalize(e.text)))
    for text, where in seen_text.items():
        if len(where) > 1:
            kind = "across splits (LEAKAGE)" if len(set(where)) > 1 else "within a split"
            level = report.errors if len(set(where)) > 1 else report.warnings
            level.append(f"exact duplicate {kind}: {text[:40]!r} in {sorted(set(where))}")
    for bag, variants in seen_bag.items():
        texts = {text for _, text in variants}
        if len(texts) > 1 and len({split for split, _ in variants}) > 1:
            report.errors.append(
                f"near-duplicate (same words, different order) across splits: {bag[:5]}"
            )
    train_balance = report.class_balance.get("train", {})
    for label in labels:
        n = train_balance.get(label, 0)
        if n < min_per_class:
            report.errors.append(f"class {label!r} has {n} train examples (< {min_per_class})")
    if train_balance:
        nonzero = [n for n in train_balance.values() if n > 0]
        if nonzero and max(nonzero) / min(nonzero) > imbalance_ratio:
            report.warnings.append(
                f"class imbalance in train: max/min = {max(nonzero)}/{min(nonzero)} "
                f"(> {imbalance_ratio}); read macro-F1, not accuracy"
            )
    return report
