"""Torch-free tests of the transformer script's pure logic.

The training loop (`finetune`) is UNTESTED in this repo's CI: torch is not installed.
"""

import pytest
from pydantic import ValidationError

from urduclf.labels import LABELS
from urduclf.transformer import TransformerConfig, iter_batches, label_maps, pad_batch


def test_model_id_is_required_and_validated():
    with pytest.raises(ValidationError):
        TransformerConfig()  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        TransformerConfig(model_id="", revision="r")
    with pytest.raises(ValidationError):
        TransformerConfig(model_id="m", revision="r", learning_rate=0)
    with pytest.raises(ValidationError):
        TransformerConfig(model_id="m", revision="r", surprise=1)  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        TransformerConfig(model_id="m")  # type: ignore[call-arg]  # revision required
    assert TransformerConfig(model_id="some/encoder", revision="abc").epochs == 3


def test_label_maps_stable_and_match_labels():
    to_id, to_label = label_maps()
    assert sorted(to_id) == sorted(LABELS)
    assert all(to_label[i] == lab for lab, i in to_id.items())


def test_batches_cover_everything_once_and_are_seeded():
    items = list(range(10))
    a = list(iter_batches(items, 3, seed=1, shuffle=True))
    b = list(iter_batches(items, 3, seed=1, shuffle=True))
    assert a == b and sorted(x for batch in a for x in batch) == items
    assert [len(x) for x in a] == [3, 3, 3, 1]
    assert next(iter_batches(items, 4, seed=0, shuffle=False)) == [0, 1, 2, 3]
    with pytest.raises(ValueError):
        list(iter_batches(items, 0, seed=0, shuffle=False))


def test_padding_and_truncation():
    ids, mask = pad_batch([[5, 6, 7, 8], [9]], pad_id=0, max_length=3)
    assert ids == [[5, 6, 7], [9, 0, 0]]
    assert mask == [[1, 1, 1], [1, 0, 0]]
    with pytest.raises(ValueError):
        pad_batch([], 0, 8)
