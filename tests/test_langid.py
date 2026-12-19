from urduclf.langid import detect_language


def test_urdu_script():
    r = detect_language("وزیراعظم نے قومی اسمبلی میں خطاب کیا")
    assert (r.language, r.script, r.heuristic) == ("urdu", "arabic", False)
    assert r.urdu_letters > 0


def test_english_marked_heuristic():
    r = detect_language("Prime minister addresses parliament on the budget")
    assert (r.language, r.script, r.heuristic) == ("english", "latin", True)


def test_roman_urdu():
    assert (
        detect_language("Pakistan ne match jeet kar series apne naam kar li").language
        == "roman_urdu"
    )
    assert detect_language("Hukumat aur opposition ke darmiyan mazakraat").language == "roman_urdu"


def test_mixed_script():
    assert detect_language("پاکستان کی ٹیم wins the series یہ خبر").language == "mixed"


def test_no_letters_is_unknown():
    for text in ("", "   ", "12345 !!!", "۱۲۳"):
        assert detect_language(text).language == "unknown"


def test_digits_do_not_flip_script():
    assert detect_language("120 رنز پر ڈھیر").language == "urdu"
