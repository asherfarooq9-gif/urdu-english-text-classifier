import json

import pytest

from urduclf.data import (
    DataError,
    Example,
    banner,
    load_jsonl,
    load_meta,
    load_splits,
    validate_splits,
)
from urduclf.labels import LABELS


def write(path, rows):
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")


def ex(i, text, label="sports"):
    return Example(id=str(i), text=text, label=label)


def test_toy_data_loads_and_is_balanced(toy_splits, toy_dir):
    assert set(toy_splits) == {"train", "test"}
    assert len(toy_splits["train"]) == 80 and len(toy_splits["test"]) == 20
    report = validate_splits(toy_splits)
    assert report.ok, report.errors
    assert all(n == 16 for n in report.class_balance["train"].values())
    assert load_meta(toy_dir).kind == "toy"
    assert "NOT a benchmark" in banner(load_meta(toy_dir))


def test_bad_records_rejected(tmp_path):
    p = tmp_path / "x.jsonl"
    for row in (
        {"id": "1", "text": "hi", "label": "weather"},
        {"id": "1", "text": "hi"},
        {"id": "1", "text": "hi", "label": "sports", "extra": 1},
        {"id": "1", "text": "  \u200b ", "label": "sports"},
        {"id": "", "text": "hi", "label": "sports"},
    ):
        write(p, [row])
        with pytest.raises(DataError):
            load_jsonl(p)
    p.write_text("{not json", encoding="utf-8")
    with pytest.raises(DataError):
        load_jsonl(p)
    p.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(DataError, match="UTF-8"):
        load_jsonl(p)
    p.write_text("\n\n", encoding="utf-8")
    with pytest.raises(DataError, match="no examples"):
        load_jsonl(p)


def test_missing_file_and_missing_train(tmp_path):
    with pytest.raises(DataError):
        load_jsonl(tmp_path / "nope.jsonl")
    write(tmp_path / "test.jsonl", [{"id": "1", "text": "hi", "label": "sports"}])
    with pytest.raises(DataError, match=r"train\.jsonl is required"):
        load_splits(tmp_path)


def test_size_limit(tmp_path, monkeypatch):
    p = tmp_path / "x.jsonl"
    write(p, [{"id": "1", "text": "hi", "label": "sports"}])
    monkeypatch.setattr("urduclf.data.MAX_FILE_BYTES", 5)
    with pytest.raises(DataError, match="exceeds"):
        load_jsonl(p)


def test_leakage_detected_across_splits():
    train = [ex(i, f"headline number {i}", LABELS[i % 5]) for i in range(20)]
    test = [ex("t1", "Headline Number 3 ", "business")]  # same after normalisation
    report = validate_splits({"train": train, "test": test})
    assert any("LEAKAGE" in e for e in report.errors)


def test_near_duplicate_reordered_words():
    train = [ex(i, f"alpha {i} beta", LABELS[i % 5]) for i in range(20)]
    test = [ex("t1", "beta alpha 3")]
    report = validate_splits({"train": train, "test": test})
    assert any("near-duplicate" in e for e in report.errors)


def test_duplicate_ids_and_within_split_duplicates():
    rows = [ex(1, "same words here"), ex(1, "same words here"), ex(2, "other")]
    report = validate_splits({"train": rows}, min_per_class=0)
    assert any("duplicate id" in e for e in report.errors)
    assert any("within a split" in w for w in report.warnings)


def test_class_balance_errors_and_warnings():
    rows = [ex(i, f"sport story {i}", "sports") for i in range(30)]
    rows += [ex(100 + i, f"biz story {i}", "business") for i in range(3)]
    report = validate_splits({"train": rows}, min_per_class=3)
    assert any("politics" in e for e in report.errors)  # absent class
    assert any("imbalance" in w for w in report.warnings)


def test_meta_variants(tmp_path):
    assert load_meta(tmp_path).kind == "unspecified"
    assert "unspecified" in banner(load_meta(tmp_path))
    (tmp_path / "meta.json").write_text('{"kind": "bogus"}')
    with pytest.raises(DataError):
        load_meta(tmp_path)
    (tmp_path / "meta.json").write_text('{"kind": "real", "name": "n", "license": "CC0"}')
    assert "CC0" in banner(load_meta(tmp_path))
