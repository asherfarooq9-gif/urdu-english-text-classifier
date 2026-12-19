"""Command line: validate-data, train, evaluate, errors, serve."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from urduclf import errors as er
from urduclf import evaluate as ev
from urduclf.config import ConfigError, Settings, check_startup_safety
from urduclf.data import (
    DataError,
    Example,
    banner,
    load_meta,
    load_splits,
    validate_splits,
)
from urduclf.model import (
    ModelConfig,
    ModelError,
    cross_validated_proba,
    load_model,
    save_model,
    train,
)


def _model_config(args: argparse.Namespace) -> ModelConfig:
    return ModelConfig(classifier=args.classifier, seed=args.seed)


def cmd_validate(args: argparse.Namespace) -> int:
    directory = Path(args.data_dir)
    meta = load_meta(directory)
    splits = load_splits(directory)
    report = validate_splits(splits)
    print(banner(meta))
    print(json.dumps({"counts": report.counts, "class_balance": report.class_balance}, indent=2))
    for w in report.warnings:
        print(f"WARNING: {w}")
    for e in report.errors:
        print(f"ERROR: {e}")
    print("OK" if report.ok else "FAILED")
    return 0 if report.ok else 1


def _require_valid(splits: dict[str, list[Example]]) -> None:
    """Refuse to train/evaluate on data with leakage or other validation errors."""
    report = validate_splits(splits)
    if not report.ok:
        raise DataError(
            "dataset failed validation (run `urduclf validate-data`): "
            + "; ".join(report.errors[:3])
        )


def cmd_train(args: argparse.Namespace) -> int:
    directory = Path(args.data_dir)
    meta = load_meta(directory)
    splits = load_splits(directory)
    _require_valid(splits)
    model = train(splits["train"], _model_config(args), meta.model_dump())
    save_model(model, Path(args.out))
    print(f"{banner(meta)}\nsaved {args.out} (n_train={len(splits['train'])})")
    return 0


def _write(path: str | None, text: str) -> None:
    if path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")


def cmd_evaluate(args: argparse.Namespace) -> int:
    """Cross-validate on train (and score a held-out split if present)."""
    directory = Path(args.data_dir)
    meta = load_meta(directory)
    splits = load_splits(directory)
    _require_valid(splits)
    cfg = _model_config(args)
    sections: list[str] = []
    y, proba, classes = cross_validated_proba(splits["train"], cfg, n_splits=args.folds)
    train_texts = [e.text for e in splits["train"]]
    preds = [classes[i] for i in proba.argmax(axis=1)]
    cv = ev.evaluate(
        y,
        preds,
        proba,
        classes,
        train_texts,
        n_boot=args.boot,
        seed=args.seed,
        threshold=args.threshold,
    )
    sections.append(
        ev.render_markdown(cv, banner(meta), f"{args.folds}-fold cross-validation (train)")
    )
    held = splits.get("test") or splits.get("dev")
    if held:
        model = train(splits["train"], cfg, meta.model_dump())
        texts = [e.text for e in held]
        hp = model.predict_proba(texts)
        hy = [e.label for e in held]
        hpred = [model.labels[i] for i in hp.argmax(axis=1)]
        rep = ev.evaluate(
            hy,
            hpred,
            hp,
            model.labels,
            texts,
            n_boot=args.boot,
            seed=args.seed,
            threshold=args.threshold,
        )
        sections.append(ev.render_markdown(rep, banner(meta), "Held-out split"))
        errs = er.find_errors([e.id for e in held], texts, hy, hp, model.labels)
        sections.append(er.render_markdown(errs, banner(meta)))
    text = "\n".join(sections)
    print(text)
    _write(args.report, text)
    return 0


def cmd_errors(args: argparse.Namespace) -> int:
    directory = Path(args.data_dir)
    meta = load_meta(directory)
    splits = load_splits(directory)
    model = load_model(Path(args.model))
    if args.split not in splits:
        raise DataError(f"no {args.split}.jsonl in {directory.name}")
    held = splits[args.split]
    texts = [e.text for e in held]
    proba = model.predict_proba(texts)
    errs = er.find_errors([e.id for e in held], texts, [e.label for e in held], proba, model.labels)
    print(er.render_markdown(errs, banner(meta), limit=args.limit))
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from urduclf.api import create_app
    from urduclf.logging_setup import configure_logging

    settings = Settings()
    if args.host:
        settings = settings.model_copy(update={"host": args.host})
    check_startup_safety(settings)
    configure_logging()
    app = create_app(settings)
    uvicorn.run(app, host=settings.host, port=settings.port, log_config=None)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="urduclf", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--data-dir", default="data/toy")
        p.add_argument("--classifier", choices=["logreg", "svm"], default="logreg")
        p.add_argument("--seed", type=int, default=0)

    v = sub.add_parser("validate-data", help="schema, duplicates/leakage, class balance")
    v.add_argument("--data-dir", default="data/toy")
    v.set_defaults(func=cmd_validate)

    t = sub.add_parser("train", help="fit on train.jsonl and save the model")
    common(t)
    t.add_argument("--out", default="models/baseline.joblib")
    t.set_defaults(func=cmd_train)

    e = sub.add_parser("evaluate", help="cross-validated + held-out evaluation report")
    common(e)
    e.add_argument("--folds", type=int, default=5)
    e.add_argument("--boot", type=int, default=1000)
    e.add_argument("--threshold", type=float, default=0.45)
    e.add_argument("--report", help="also write the markdown report here")
    e.set_defaults(func=cmd_evaluate)

    x = sub.add_parser("errors", help="list misclassified examples of a saved model")
    x.add_argument("--data-dir", default="data/toy")
    x.add_argument("--model", default="models/baseline.joblib")
    x.add_argument("--split", choices=["train", "dev", "test"], default="test")
    x.add_argument("--limit", type=int, default=30)
    x.set_defaults(func=cmd_errors)

    s = sub.add_parser("serve", help="run the API (config via URDUCLF_* env vars)")
    s.add_argument("--host")
    s.set_defaults(func=cmd_serve)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (DataError, ModelError, ConfigError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
