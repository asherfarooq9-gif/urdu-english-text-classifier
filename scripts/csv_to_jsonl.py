"""Convert a CSV of (text, category) rows to deduplicated, stratified train/dev/test JSONL.

Usage:
    python scripts/csv_to_jsonl.py raw.csv out_dir --text-col headline --label-col category \
        --map "sport=sports" --map "science-technology=technology" --drop world

Why it exists: duplicates must be removed BEFORE splitting, otherwise the same headline
lands in train and test and inflates every metric. Rows whose label is not mapped to one
of the project labels are dropped and counted, never silently kept.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from urduclf.labels import LABELS
from urduclf.preprocess import normalize


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv_path")
    ap.add_argument("out_dir")
    ap.add_argument("--text-col", required=True)
    ap.add_argument("--label-col", required=True)
    ap.add_argument("--map", action="append", default=[], help="source=target label mapping")
    ap.add_argument("--drop", action="append", default=[], help="source labels to discard")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dev-frac", type=float, default=0.1)
    ap.add_argument("--test-frac", type=float, default=0.2)
    args = ap.parse_args(argv)

    mapping = dict(m.split("=", 1) for m in args.map)
    seen: set[str] = set()
    by_label: dict[str, list[str]] = defaultdict(list)
    stats: Counter[str] = Counter()
    csv.field_size_limit(1 << 20)
    with open(
        args.csv_path, encoding="utf-8-sig", newline=""
    ) as handle:  # -sig strips an Excel BOM
        reader = csv.DictReader(handle)
        missing = {args.text_col, args.label_col} - set(reader.fieldnames or [])
        if missing:
            print(f"error: column(s) not found: {sorted(missing)}", file=sys.stderr)
            return 2
        for row in reader:
            text = (row.get(args.text_col) or "").strip()
            raw_label = (row.get(args.label_col) or "").strip()
            label = mapping.get(raw_label, raw_label)
            key = normalize(text)
            if raw_label in args.drop or label not in LABELS:
                stats["dropped_label"] += 1
            elif not key:
                stats["dropped_empty"] += 1
            elif key in seen:
                stats["dropped_duplicate"] += 1
            else:
                seen.add(key)
                by_label[label].append(text)
    rng = random.Random(args.seed)  # noqa: S311  # nosec B311 - reproducible split, not crypto
    splits: dict[str, list[dict[str, str]]] = {"train": [], "dev": [], "test": []}
    for label, texts in sorted(by_label.items()):
        rng.shuffle(texts)
        n_test = round(len(texts) * args.test_frac)
        n_dev = round(len(texts) * args.dev_frac)
        parts = {
            "test": texts[:n_test],
            "dev": texts[n_test : n_test + n_dev],
            "train": texts[n_test + n_dev :],
        }
        for split, items in parts.items():
            for i, text in enumerate(items):
                splits[split].append(
                    {"id": f"{label[:3]}-{split}-{i:06d}", "text": text, "label": label}
                )
    if not any(splits.values()):
        print(f"error: no usable rows ({dict(stats)})", file=sys.stderr)
        return 2
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for split, rows in splits.items():
        if not rows:  # an empty optional split must not leave an empty file behind
            continue
        with (out / f"{split}.jsonl").open("w", encoding="utf-8") as handle:
            for r in rows:
                handle.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({"kept": {k: len(v) for k, v in splits.items()}, **stats}), file=sys.stderr)
    print(
        "Now write meta.json (kind=real, name, license) and run: urduclf validate-data",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
