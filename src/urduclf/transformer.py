"""Optional multilingual-encoder fine-tune. NOT RUN END-TO-END HERE.

Status (be honest about it):
* The pure logic in this module (config validation, label maps, batching,
  padding) is unit-tested without torch.
* ``finetune`` itself needs ``torch`` and ``transformers``. They were NOT
  installed in the development sandbox (PyPI torch is a multi-GB CUDA build,
  the CPU wheel index and huggingface.co are unreachable), so the training loop
  is **UNTESTED**. Run it on a laptop/Colab and treat the first run as the test.
* ``model_id`` and ``revision`` are REQUIRED config values with no default: the project does
  not endorse or ship any specific checkpoint. Pick a multilingual encoder that
  covers Urdu and check its licence yourself.

Run::

    pip install torch transformers
    python -m urduclf.transformer --config transformer.json --data-dir data/toy

``transformer.json`` example (placeholders, fill in yourself)::

    {"model_id": "<multilingual-encoder-id>", "revision": "<commit-sha>", "epochs": 3}

The loop accepts an injected ``model``/``tokenizer`` so a tiny randomly
initialised model built from a config can be used for a CPU smoke test.
"""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ConfigDict, Field

from urduclf.data import Example, load_splits
from urduclf.labels import LABELS

_T = TypeVar("_T")


class TransformerConfig(BaseModel):
    """Validated fine-tune settings. ``model_id`` has no default on purpose."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_id: str = Field(min_length=1, max_length=256)
    # Pin an exact commit/tag so the download is reproducible and cannot silently change.
    revision: str = Field(min_length=1, max_length=128)
    max_length: int = Field(64, ge=8, le=512)
    epochs: int = Field(3, ge=1, le=50)
    batch_size: int = Field(16, ge=1, le=256)
    learning_rate: float = Field(2e-5, gt=0, le=1e-2)
    seed: int = 0
    output_dir: Path = Path("models/transformer")
    local_files_only: bool = False


def label_maps(labels: Sequence[str] = LABELS) -> tuple[dict[str, int], dict[int, str]]:
    """Stable label <-> id maps (sorted so training and serving agree)."""
    ordered = sorted(set(labels))
    return {lab: i for i, lab in enumerate(ordered)}, dict(enumerate(ordered))


def iter_batches(
    items: Sequence[_T], batch_size: int, *, seed: int, shuffle: bool
) -> Iterator[list[_T]]:
    """Yield batches; shuffling is seeded so runs are reproducible."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    order = list(range(len(items)))
    if shuffle:
        random.Random(seed).shuffle(order)  # noqa: S311  # nosec B311 - reproducible shuffling, not crypto
    for start in range(0, len(order), batch_size):
        yield [items[i] for i in order[start : start + batch_size]]


def pad_batch(
    sequences: Sequence[Sequence[int]], pad_id: int, max_length: int
) -> tuple[list[list[int]], list[list[int]]]:
    """Truncate to ``max_length`` and right-pad; returns (input_ids, attention_mask)."""
    if not sequences:
        raise ValueError("empty batch")
    cut = [list(s[:max_length]) for s in sequences]
    width = max(len(s) for s in cut)
    ids = [s + [pad_id] * (width - len(s)) for s in cut]
    mask = [[1] * len(s) + [0] * (width - len(s)) for s in cut]
    return ids, mask


def finetune(
    cfg: TransformerConfig,
    train: list[Example],
    dev: list[Example] | None = None,
    *,
    model: Any = None,
    tokenizer: Any = None,
) -> dict[str, Any]:  # pragma: no cover - needs torch; UNTESTED here
    """Fine-tune and return ``{"dev_macro_f1": float | None, "history": [...]}``."""
    import torch  # lazy: keeps the rest of the package torch-free

    label_to_id, id_to_label = label_maps()
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if model is None or tokenizer is None:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            cfg.model_id, revision=cfg.revision, local_files_only=cfg.local_files_only
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            cfg.model_id,
            revision=cfg.revision,
            num_labels=len(label_to_id),
            id2label=id_to_label,
            label2id=label_to_id,
            local_files_only=cfg.local_files_only,
        )
    pad_id = tokenizer.pad_token_id or 0
    optimiser = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)

    def tensors(batch: list[Example]) -> tuple[Any, Any, Any]:
        enc = [
            tokenizer(e.text, truncation=True, max_length=cfg.max_length)["input_ids"]
            for e in batch
        ]
        ids, mask = pad_batch(enc, pad_id, cfg.max_length)
        labels = [label_to_id[e.label] for e in batch]
        return torch.tensor(ids), torch.tensor(mask), torch.tensor(labels)

    history: list[dict[str, float]] = []
    for epoch in range(cfg.epochs):
        model.train()
        total = 0.0
        for batch in iter_batches(train, cfg.batch_size, seed=cfg.seed + epoch, shuffle=True):
            ids, mask, labels = tensors(batch)
            out = model(input_ids=ids, attention_mask=mask, labels=labels)
            out.loss.backward()
            optimiser.step()
            optimiser.zero_grad()
            total += float(out.loss) * len(batch)
        history.append({"epoch": epoch + 1, "train_loss": total / len(train)})
    dev_f1 = None
    if dev:
        from urduclf.evaluate import evaluate

        model.eval()
        probs: list[list[float]] = []
        with torch.no_grad():
            for batch in iter_batches(dev, cfg.batch_size, seed=0, shuffle=False):
                ids, mask, _ = tensors(batch)
                logits = model(input_ids=ids, attention_mask=mask).logits
                probs += torch.softmax(logits, dim=-1).tolist()
        import numpy as np

        proba = np.asarray(probs, dtype=np.float64)
        classes = [id_to_label[i] for i in range(len(id_to_label))]
        preds = [classes[i] for i in proba.argmax(axis=1)]
        rep = evaluate([e.label for e in dev], preds, proba, classes, [e.text for e in dev])
        dev_f1 = rep["macro_f1"]
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)
    return {"dev_macro_f1": dev_f1, "history": history}


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - needs torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="JSON file with TransformerConfig fields")
    parser.add_argument("--data-dir", default="data/toy")
    args = parser.parse_args(argv)
    cfg = TransformerConfig.model_validate(
        json.loads(Path(args.config).read_text(encoding="utf-8"))
    )
    splits = load_splits(Path(args.data_dir))
    result = finetune(cfg, splits["train"], splits.get("dev") or splits.get("test"))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
