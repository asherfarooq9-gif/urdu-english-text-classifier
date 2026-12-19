"""Script-based language identification with a Roman-Urdu *heuristic*.

What is reliable and what is not:

* **Script detection is deterministic.** Each letter is assigned to the Arabic
  or Latin script by Unicode block. Arabic-script text is reported as
  ``urdu`` *by assumption*: Arabic, Persian, Pashto and Sindhi share the
  script. Urdu-specific letters (ٹ ڈ ڑ ں ے ھ گ ...) raise ``urdu_letters`` so a
  caller can see how strong the evidence is.
* **Roman Urdu vs English is a heuristic.** Both are Latin script. We count
  hits against two small hand-written function-word lists. It is cheap and
  transparent, it is wrong on very short or code-mixed text, and it has not
  been benchmarked. Results from this path carry ``heuristic=True``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from urduclf.preprocess import is_arabic_script_char, normalize
from urduclf.tokenize import split_words

Language = Literal["urdu", "english", "roman_urdu", "mixed", "unknown"]

# Letters that occur in Urdu but not in standard Arabic: strong evidence for Urdu.
_URDU_ONLY_LETTERS = frozenset("ٹڈڑںےھگچپژ\u06c1\u06d2")

# Function words and very common verbs of Roman Urdu that are not ordinary
# English words. Deliberately excludes ambiguous items ("main", "to", "me").
_ROMAN_URDU_WORDS = frozenset(
    [
        "hai",
        "hain",
        "tha",
        "thi",
        "thay",
        "hoga",
        "hogi",
        "hua",
        "hui",
        "hue",
        "ka",
        "ki",
        "ke",
        "ko",
        "ne",
        "mein",
        "se",
        "par",
        "pe",
        "aur",
        "ya",
        "bhi",
        "nahi",
        "nahin",
        "kya",
        "kyun",
        "kiya",
        "kiye",
        "gaya",
        "gayi",
        "gaye",
        "kar",
        "karna",
        "kia",
        "diya",
        "diye",
        "liya",
        "liye",
        "lekin",
        "magar",
        "agar",
        "jab",
        "tab",
        "yeh",
        "woh",
        "iss",
        "uss",
        "apna",
        "apni",
        "hamari",
        "hamara",
        "unka",
        "unki",
        "naya",
        "nayi",
        "naye",
        "bohat",
        "bahut",
        "sab",
        "kuch",
        "koi",
        "ab",
        "abhi",
        "phir",
        "sirf",
        "hi",
        "ho",
        "raha",
        "rahi",
        "rahe",
        "wazir",
        "hukumat",
        "awam",
        "elaan",
        "jeet",
        "hasil",
        "izafa",
        "darmiyan",
        "khilaf",
        "mashoor",
        "qeemat",
    ]
)

# Frequent English function words, used to veto a Roman-Urdu verdict.
_ENGLISH_WORDS = frozenset(
    [
        "the",
        "a",
        "an",
        "and",
        "or",
        "of",
        "to",
        "in",
        "on",
        "at",
        "for",
        "with",
        "by",
        "from",
        "as",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "it",
        "its",
        "this",
        "that",
        "these",
        "those",
        "after",
        "before",
        "over",
        "under",
        "into",
        "amid",
        "new",
        "says",
        "said",
        "will",
        "has",
        "have",
        "had",
        "not",
        "no",
        "but",
        "they",
        "their",
        "his",
        "her",
    ]
)

_MIN_ROMAN_URDU_RATIO = 0.2


@dataclass(frozen=True)
class LangResult:
    """Outcome of :func:`detect_language`."""

    language: Language
    script: Literal["arabic", "latin", "mixed", "none"]
    heuristic: bool  # True when the verdict depends on word lists, not only script
    urdu_letters: int  # count of Urdu-specific letters (evidence strength)


def _script_counts(text: str) -> tuple[int, int, int]:
    arabic = latin = urdu = 0
    for ch in text:
        if is_arabic_script_char(ch) and ch.isalpha():
            arabic += 1
            urdu += ch in _URDU_ONLY_LETTERS
        elif ch.isascii() and ch.isalpha():
            latin += 1
    return arabic, latin, urdu


def _latin_language(text: str) -> Language:
    tokens = split_words(normalize(text))
    words = [t for t in tokens if t.isascii() and t.isalpha()]
    if not words:
        return "unknown"
    roman = sum(w in _ROMAN_URDU_WORDS for w in words)
    english = sum(w in _ENGLISH_WORDS for w in words)
    if roman > english and roman / len(words) >= _MIN_ROMAN_URDU_RATIO:
        return "roman_urdu"
    return "english"


def detect_language(text: str) -> LangResult:
    """Classify ``text`` as Urdu, English, Roman Urdu, mixed or unknown."""
    arabic, latin, urdu = _script_counts(text)
    total = arabic + latin
    if total == 0:
        return LangResult("unknown", "none", False, 0)
    if arabic and latin:
        minority = min(arabic, latin) / total
        if minority >= 0.2:
            return LangResult("mixed", "mixed", True, urdu)
    if arabic >= latin:
        return LangResult("urdu", "arabic", False, urdu)
    return LangResult(_latin_language(text), "latin", True, urdu)
