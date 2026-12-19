"""Unicode-aware text normalisation for Urdu, English and Roman Urdu.

Why this module exists: the same Urdu word can be encoded many ways (Arabic vs
Persian/Urdu letter forms, presentation forms from PDFs, invisible joiners,
three different digit sets). A bag-of-features model treats each encoding as a
different word, so we collapse them *before* featurisation.

Every step is linear in the input length. In particular URL/mention stripping
walks whitespace-separated tokens instead of using a regex with nested
quantifiers, so hostile input cannot trigger catastrophic backtracking (ReDoS).
"""

from __future__ import annotations

import unicodedata
from typing import Literal

# --- Normal form -----------------------------------------------------------
# We use NFKC rather than NFC. NFC only fixes canonical equivalence (e.g. a
# base letter + combining hamza vs the precomposed letter). NFKC additionally
# folds *compatibility* characters that appear in real scraped text:
#   * Arabic presentation forms (U+FB50-FDFF, U+FE70-FEFF) from copy-pasted PDFs
#     become the ordinary letters, e.g. U+FEFB (lam-alef) -> lam + alef,
#     U+FDF2 -> the word Allah.
#   * full-width Latin letters/digits and ligatures such as "fi".
# Cost: NFKC is lossy (superscripts, circled digits are flattened). For topic
# classification that loss is irrelevant; for round-tripping text it would not
# be, which is why we never overwrite stored raw text.
_NORMAL_FORM: Literal["NFKC"] = "NFKC"

# --- Letter variants -------------------------------------------------------
# Arabic keyboards emit different code points than Urdu keyboards for letters
# that look (almost) identical. Mapping them onto the Urdu code point stops the
# vocabulary from splitting in two.
_VARIANT_MAP = {
    "\u064a": "\u06cc",  # ARABIC YEH            -> FARSI YEH (Urdu choti ye)
    "\u0649": "\u06cc",  # ALEF MAKSURA          -> FARSI YEH
    "\u0643": "\u06a9",  # ARABIC KAF            -> KEHEH (Urdu kaf)
    "\u0647": "\u06c1",  # ARABIC HEH            -> HEH GOAL (Urdu he)
    "\u06d5": "\u06c1",  # AE (Uyghur/Kurdish he)-> HEH GOAL
}
# U+06BE (do-chashmi he) is deliberately NOT mapped: it is a distinct Urdu
# letter used for aspiration (e.g. bhai), not a variant of he.

# --- Invisible characters --------------------------------------------------
_ZWNJ = "\u200c"
_INVISIBLE = frozenset(
    {
        "\u200b",  # zero width space
        "\u200d",  # zero width joiner
        "\u200e",  # left-to-right mark
        "\u200f",  # right-to-left mark
        "\u2060",  # word joiner
        "\ufeff",  # BOM / zero width no-break space
        "\u00ad",  # soft hyphen
        "\u0640",  # tatweel (kashida) - purely typographic elongation
    }
    | {chr(c) for c in range(0x202A, 0x202F)}  # bidi embeddings / overrides
    | {chr(c) for c in range(0x2066, 0x206A)}  # bidi isolates
)

ZwnjPolicy = Literal["space", "remove"]


def _is_diacritic(ch: str) -> bool:
    """True for Arabic-script marks (harakat, superscript alef, Quranic marks).

    Restricted to the Arabic blocks on purpose: Roman Urdu text may carry
    Latin accents that we should not touch, and U+0654 hamza above is already
    folded into precomposed letters (e.g. U+06C2) by NFKC.
    """
    cp = ord(ch)
    in_arabic = 0x0600 <= cp <= 0x06FF or 0x0750 <= cp <= 0x077F or 0x08A0 <= cp <= 0x08FF
    return in_arabic and unicodedata.category(ch) == "Mn"


def _normalise_chars(text: str, zwnj: ZwnjPolicy, strip_diacritics: bool) -> str:
    out: list[str] = []
    for ch in text:
        if ch == _ZWNJ:
            # Urdu typists use ZWNJ to stop joining *between* word parts
            # (e.g. "ہو‌گا"). Treating it as a space yields tokens that exist in
            # the vocabulary; deleting it would invent rare fused tokens.
            out.append(" " if zwnj == "space" else "")
        elif ch in _INVISIBLE or (strip_diacritics and _is_diacritic(ch)):
            continue
        elif unicodedata.category(ch) == "Nd":
            # Arabic-Indic (U+0660..), Extended Arabic-Indic (U+06F0..), full-width ...
            out.append(str(unicodedata.decimal(ch)))
        else:
            out.append(_VARIANT_MAP.get(ch, ch))
    return "".join(out)


def _scheme_start(token: str) -> int:
    """Index where an http:// or https:// URL starts inside ``token`` (-1 if none).

    Offsets are computed on the original string, not on ``token.lower()``: lowercasing
    can change the length of some characters and would shift the cut.
    """
    pos = token.find("://")
    while pos >= 0:
        for scheme in ("https", "http"):
            start = pos - len(scheme)
            if start >= 0 and token[start:pos].lower() == scheme:
                return start
        pos = token.find("://", pos + 3)
    return -1


def _strip_urls_and_mentions(text: str) -> str:
    """Drop URLs, e-mail addresses and @mentions; keep hashtag words.

    Linear scan over whitespace-separated tokens (no regex backtracking).
    A URL glued to preceding text ("خبرhttps://x.co") is cut at the scheme.
    """
    kept: list[str] = []
    for token in text.split():
        cut = _scheme_start(token)
        if cut >= 0:
            token = token[:cut]
        elif token[:4].lower() == "www." or ("@" in token and not token.startswith("#")):
            # www. links, @mentions and e-mail addresses
            continue
        if token.startswith("#"):
            token = token.lstrip("#")
        if token:
            kept.append(token)
    return " ".join(kept)


def normalize(
    text: str,
    *,
    zwnj: ZwnjPolicy = "space",
    strip_diacritics: bool = True,
    lowercase: bool = True,
) -> str:
    """Return the canonical form of ``text`` used by every downstream component.

    Order matters: compatibility folding first (so presentation forms become
    ordinary letters), then variant/diacritic/digit mapping, then URL removal,
    then whitespace collapsing.
    """
    text = unicodedata.normalize(_NORMAL_FORM, text)
    text = _normalise_chars(text, zwnj, strip_diacritics)
    text = _strip_urls_and_mentions(text)
    if lowercase:
        text = text.casefold()
    return " ".join(text.split())


def is_arabic_script_char(ch: str) -> bool:
    """True if ``ch`` belongs to the Arabic script blocks (covers Urdu)."""
    cp = ord(ch)
    return (
        0x0600 <= cp <= 0x06FF
        or 0x0750 <= cp <= 0x077F
        or 0x08A0 <= cp <= 0x08FF
        or 0xFB50 <= cp <= 0xFDFF
        or 0xFE70 <= cp <= 0xFEFF
    )


def squeeze_urdu_spaces(text: str) -> str:
    """Remove a space sitting between two Arabic-script letters.

    Urdu writers disagree on whether compounds are one word or two
    ("ہوگا" vs "ہو گا"), and ZWNJ handling creates the same ambiguity.
    Character n-grams built from the squeezed string are identical for both
    spellings. Latin text keeps its spaces so English word boundaries survive.
    """
    out: list[str] = []
    n = len(text)
    for i, ch in enumerate(text):
        if (
            ch == " "
            and 0 < i < n - 1
            and is_arabic_script_char(text[i - 1])
            and is_arabic_script_char(text[i + 1])
            and unicodedata.category(text[i - 1]).startswith("L")
            and unicodedata.category(text[i + 1]).startswith("L")
        ):
            continue
        out.append(ch)
    return "".join(out)


def normalize_for_chars(text: str) -> str:
    """Normalise then squeeze Urdu spaces: the input of the char n-gram branch."""
    return squeeze_urdu_spaces(normalize(text))
