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
