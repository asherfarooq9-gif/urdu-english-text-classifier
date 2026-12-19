import csv
import importlib.util
import json
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "csv_to_jsonl.py"


def load():
    spec = importlib.util.spec_from_file_location("csv_to_jsonl", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_convert_dedups_maps_and_splits(tmp_path):
    rows = [(f"headline {i} about cricket", "sport") for i in range(20)]
    rows += [("headline 0 about cricket", "sport"), ("HEADLINE 1 about   cricket", "sport")]  # dups
    rows += [(f"story {i} on shares", "business") for i in range(10)]
    rows += [("something", "weather"), ("", "business")]
    src = tmp_path / "raw.csv"
    with src.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["headline", "category"])
        w.writerows(rows)
    out = tmp_path / "out"
    code = load().main(
        [
            str(src),
            str(out),
            "--text-col",
            "headline",
            "--label-col",
            "category",
            "--map",
            "sport=sports",
        ]
    )
    assert code == 0
    sets = {
        s: [json.loads(x) for x in (out / f"{s}.jsonl").read_text().splitlines()]
        for s in ("train", "dev", "test")
    }
    assert sum(len(v) for v in sets.values()) == 30
    texts = [r["text"].lower() for v in sets.values() for r in v]
    assert len(texts) == len(set(texts))  # no cross-split leakage by construction
    assert {r["label"] for v in sets.values() for r in v} == {"sports", "business"}


def test_bom_bad_column_and_empty_splits(tmp_path):
    src = tmp_path / "raw.csv"
    body = "headline,category\n" + "".join(f"story {i} on shares,business\n" for i in range(10))
    src.write_bytes(b"\xef\xbb\xbf" + body.encode("utf-8"))  # Excel-style BOM
    out = tmp_path / "out"
    mod = load()
    assert (
        mod.main(
            [
                str(src),
                str(out),
                "--text-col",
                "headline",
                "--label-col",
                "category",
                "--dev-frac",
                "0",
            ]
        )
        == 0
    )
    assert not (out / "dev.jsonl").exists() and (out / "train.jsonl").exists()
    assert (
        mod.main([str(src), str(tmp_path / "o2"), "--text-col", "nope", "--label-col", "category"])
        == 2
    )
    assert (
        mod.main(
            [
                str(src),
                str(tmp_path / "o3"),
                "--text-col",
                "headline",
                "--label-col",
                "category",
                "--map",
                "business=unknown",
                "--drop",
                "business",
            ]
        )
        == 2
    )
