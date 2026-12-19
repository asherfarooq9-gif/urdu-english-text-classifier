import time

import pytest

from urduclf.preprocess import normalize, normalize_for_chars, squeeze_urdu_spaces
from urduclf.tokenize import split_words, tokenize


def test_arabic_variants_map_to_urdu_letters():
    # Arabic yeh/kaf/heh vs Urdu choti ye/kaf/he
    assert normalize("\u064a\u0643\u0647") == "\u06cc\u06a9\u06c1"


def test_do_chashmi_he_is_preserved():
    assert "\u06be" in normalize("\u0628\u06be\u0627\u0626\u06cc")


def test_diacritics_and_tatweel_removed():
    assert normalize("مُحَمَّد") == normalize("محمد")
    assert normalize("اـــردو") == normalize("اردو")


def test_nfkc_folds_presentation_forms():
    assert normalize("\ufefb") == "\u0644\u0627"  # lam-alef ligature
    assert normalize("\ufdf2") == "\u0627\u0644\u0644\u06c1"  # Allah ligature, he mapped to Urdu he


def test_digits_unified():
    assert normalize("۱۲۰ رنز") == "120 رنز"
    assert normalize("٣٤") == "34"
    assert normalize("５６") == "56"


def test_zero_width_removed_and_zwnj_policy():
    assert normalize("ہو\u200bگا") == "ہوگا"
    assert normalize("ہو\u200cگا") == "ہو گا"
    assert normalize("ہو\u200cگا", zwnj="remove") == "ہوگا"
    assert normalize("a\u202eb\ufeffc") == "abc"


def test_urls_mentions_emails_stripped():
    out = normalize("خبر https://t.co/abc @user mail me a@b.com www.x.pk #sports")
    assert "http" not in out and "@" not in out and "www" not in out
    assert "sports" in out and "خبر" in out
    assert normalize("خبرhttps://t.co/x") == "خبر"


def test_empty_and_whitespace():
    assert normalize("") == ""
    assert normalize("  \n\t ") == ""
    assert tokenize("   ") == []


def test_lowercase_latin_only_effect():
    assert normalize("Prime MINISTER") == "prime minister"


def test_squeeze_makes_spacing_variants_identical():
    assert normalize_for_chars("ہو گا") == normalize_for_chars("ہوگا")
    assert squeeze_urdu_spaces("the end") == "the end"  # Latin spaces survive
    assert squeeze_urdu_spaces("a ب ") == "a ب "


def test_tokenizer_splits_urdu_punctuation():
    assert tokenize("وزیراعظم نے کہا، ہاں۔ کیا؟") == ["وزیراعظم", "نے", "کہا", "ہاں", "کیا"]
    assert split_words("t20-final 2024!") == ["t20", "final", "2024"]


@pytest.mark.parametrize(
    "payload", ["http://" * 20000, "@" * 100000, "a " * 100000, "\u200c" * 100000]
)
def test_hostile_input_is_linear_time(payload):
    start = time.perf_counter()
    normalize(payload)
    assert time.perf_counter() - start < 2.0


def test_url_cut_is_exact_even_with_length_changing_case_folds():
    assert normalize("İhttps://evil.example/x news") == normalize("İ news")
    assert normalize("HTTPS://X.CO/a b") == "b"
    assert normalize("see http:// alone") == "see alone"
