from pathlib import Path

import pytest

from urduclf.data import load_splits

TOY_DIR = Path(__file__).resolve().parent.parent / "data" / "toy"


@pytest.fixture(scope="session")
def toy_dir() -> Path:
    return TOY_DIR


@pytest.fixture(scope="session")
def toy_splits():
    return load_splits(TOY_DIR)
