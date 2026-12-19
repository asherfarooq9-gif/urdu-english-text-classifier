"""Tokenisation that does not rely on whitespace alone.

Pitfalls this avoids:
* ``str.split()`` leaves Urdu punctuation (۔ ، ؟ ؛) glued to words, because
  those code points are not ASCII punctuation.
* Splitting with a Latin-only regex such as ``\\w`` would be wrong for some
  Arabic-script marks; we decide by Unicode *category* instead.
* Urdu spacing is inconsistent (see ``preprocess.squeeze_urdu_spaces``); the
  model therefore also uses character n-grams, which are space-insensitive
  within Urdu text.
"""

from __future__ import annotations

import unicodedata

from urduclf.preprocess import normalize


def _is_word_char(ch: str) -> bool:
    """Letters, combining marks and digits are word characters; all else separates."""
    return unicodedata.category(ch)[0] in {"L", "M", "N"}


def split_words(text: str) -> list[str]:
    """Split already-normalised text into word tokens by Unicode category."""
    tokens: list[str] = []
    current: list[str] = []
    for ch in text:
        if _is_word_char(ch):
            current.append(ch)
        elif current:
            tokens.append("".join(current))
            current = []
    if current:
        tokens.append("".join(current))
    return tokens


def tokenize(text: str) -> list[str]:
    """Normalise ``text`` and return its word tokens."""
    return split_words(normalize(text))
