import json

from urduclf.cli import main


def test_validate_ok_and_fails_on_leak(toy_dir, tmp_path, capsys):
    assert main(["validate-data", "--data-dir", str(toy_dir)]) == 0
    assert "TOY DATA" in capsys.readouterr().out
    row = json.dumps(
        {"id": "leak", "text": "Senate passes bill after heated debate", "label": "politics"}
    )
    for name in ("train", "test"):
        (tmp_path / f"{name}.jsonl").write_text(row.replace("leak", name) + "\n")
    assert main(["validate-data", "--data-dir", str(tmp_path)]) == 1
    assert "LEAKAGE" in capsys.readouterr().out


def test_train_evaluate_errors_end_to_end(toy_dir, tmp_path, capsys):
    out = tmp_path / "m.joblib"
    assert main(["train", "--data-dir", str(toy_dir), "--out", str(out)]) == 0
    report = tmp_path / "r.md"
    assert (
        main(
            [
                "evaluate",
                "--data-dir",
                str(toy_dir),
                "--folds",
                "4",
                "--boot",
                "50",
                "--report",
                str(report),
            ]
        )
        == 0
    )
    text = report.read_text(encoding="utf-8")
    assert "NOT a benchmark" in text and "bootstrap CI" in text
    capsys.readouterr()
    assert main(["errors", "--data-dir", str(toy_dir), "--model", str(out)]) == 0
    assert "Error analysis" in capsys.readouterr().out


def test_cli_reports_errors_cleanly(tmp_path, capsys):
    assert main(["validate-data", "--data-dir", str(tmp_path)]) == 2
    assert "error:" in capsys.readouterr().err


def test_json_logging_never_contains_extra_text(capsys):
    import logging

    from urduclf.logging_setup import configure_logging

    configure_logging()
    logging.getLogger("t").info("hello", extra={"fields": {"chars": 3}})
    logging.getLogger("t").error("boom", exc_info=ValueError("x"))
    err = capsys.readouterr().err.splitlines()
    first = json.loads(err[0])
    assert first["chars"] == 3 and first["message"] == "hello"
    assert "ValueError" in json.loads(err[1])["exc"]


def test_missing_split_and_leaky_data_are_clean_errors(toy_dir, tmp_path, capsys):
    assert main(["errors", "--data-dir", str(toy_dir), "--split", "dev"]) == 2
    row = json.dumps({"id": "a", "text": "Senate passes bill", "label": "politics"})
    (tmp_path / "train.jsonl").write_text(row + "\n")
    (tmp_path / "test.jsonl").write_text(row.replace('"a"', '"b"') + "\n")
    assert main(["train", "--data-dir", str(tmp_path), "--out", str(tmp_path / "m.joblib")]) == 2
    assert "failed validation" in capsys.readouterr().err
