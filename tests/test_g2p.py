"""Self-checks for uraikal.g2p. Run: .venv/bin/python tests/test_g2p.py or pytest tests/test_g2p.py"""
import subprocess
import sys

from uraikal.g2p import (
    PHONES,
    SYMBOLS,
    _english_rule_fallback,
    english_word,
    phonemize,
    phonemize_word,
    read_number,
    words,
)


def test_phone_inventory_size():
    assert len(PHONES) == 74, len(PHONES)
    assert len(set(PHONES)) == 74
    assert SYMBOLS == PHONES


def test_tamil_and_code_switched_phones():
    cases = [
        ("படம்", "p a D a m"),              # ட between vowels
        ("பட்டம்", "p a T: a m"),           # doubled ட
        ("அது", "a dh ux"),                 # த between vowels; word-final u reduced
        ("பூ", "p u:"),
        ("தங்கம்", "t a ng g a m"),         # voiced after a nasal
        ("பஞ்சு", "p a ny j ux"),
        ("அன்பு", "a n b ux"),
        ("மகன்", "m a x a n"),              # க between vowels
        ("பசி", "p a s i"),
        ("செய்து", "c e y d ux"),           # voiced after ய்
        ("வெற்றி", "v e tr i"),             # ற்ற
        ("ஒன்று", "o n dr ux"),             # ன்ற
        ("கற்க", "k a R k a"),
        ("பள்ளி", "p a L: i"),
        ("தமிழ்", "t a m i zh"),
        ("ஸ்ரீ", "s r i:"),
        ("ஃபோன்", "f o: n"),
        ("ஃஜ", "z a"),
        ("வணக்கம்", "v a N a k: a m"),
        ("டாக்டர்", "T a: k T a r"),        # English in Tamil script uses Tamil rules
        ("இன்டர்நெட்", "i n T a r n e T"),  # ன்ட is a loan cluster, so ட stays voiceless
        ("meeting-க்கு", "m i: T i ng k: ux"),
        ("meeting-கு", "m i: T i ng g ux"),
        ("meeting-கள்", "m i: T i ng g a L"),
        ("phone-கள்", "f o: n g a L"),
        ("CPU-கள்", "s i: p i: y u: x a L"),
        ("UPI", "y u: p i: ai"),            # acronyms spelled out
        ("₹500", "ai n u: R ux <space> r u: b a: y"),
        ("அவன் வந்தான்.", "a v a n <space> v a n d a: n ."),
    ]
    for text, expected in cases:
        got = " ".join(phonemize(text))
        assert got == expected, f"{text!r}: got {got!r}, expected {expected!r}"


def test_phonemize_word():
    assert phonemize_word("வணக்கம்") == ["v", "a", "N", "a", "k:", "a", "m"]
    assert phonemize_word("தமிழ்") == ["t", "a", "m", "i", "zh"]
    assert phonemize_word("meeting") == ["m", "i:", "T", "i", "ng"]
    assert phonemize_word("meeting-க்கு") == ["m", "i:", "T", "i", "ng", "k:", "ux"]
    assert phonemize_word("") == []
    assert phonemize_word("   ") == []


def test_english_rule_fallback():
    for w in ("python", "station", "phone", "knight", "church", "quick", "batch", "whisper", "transcribe"):
        ph = _english_rule_fallback(w)
        assert ph, w
        assert set(ph) <= set(PHONES), (w, ph)
    assert set(english_word("xylophone")) <= set(PHONES)
    assert english_word("AI") == ["e:", "ai"]


def test_numbers_and_decimals():
    assert phonemize("2026") == phonemize("ரெண்டாயிரத்தி இருபத்தி ஆறு")
    assert phonemize("3.5") == phonemize("மூணு புள்ளி அஞ்சு")
    assert phonemize("1,50,000") == phonemize("ஒரு லட்சத்தி அம்பதாயிரம்")
    assert phonemize("9876543210") == phonemize("ஒம்பது எட்டு ஏழு ஆறு அஞ்சு நாலு மூணு ரெண்டு ஒண்ணு பூஜ்யம்")
    assert read_number("10.30") == "பத்து புள்ளி மூணு பூஜ்யம்"
    assert phonemize("10.30") == phonemize("பத்து புள்ளி மூணு பூஜ்யம்")
    assert read_number("3.50") == "மூணு புள்ளி அஞ்சு பூஜ்யம்"
    assert read_number("0.05") == "பூஜ்யம் புள்ளி பூஜ்யம் அஞ்சு"
    assert read_number("3.14159") == "மூணு புள்ளி ஒண்ணு நாலு ஒண்ணு அஞ்சு ஒம்பது"


def test_large_commas_and_currency_and_negatives():
    assert read_number("10,00,000") == "பத்து லட்சம்"
    assert read_number("1,00,00,000") == "ஒரு கோடி"
    assert read_number("1,234,567") == "பன்னெண்டு லட்சத்தி முப்பத்தி நாலாயிரத்தி ஐநூத்தி அறுபத்தி ஏழு"
    assert set(phonemize("1,00,00,00,00,000")) <= set(PHONES)

    assert phonemize("123, 456") == phonemize("நூத்தி இருபத்தி மூணு, நானூத்தி அம்பத்தி ஆறு")
    assert phonemize("1,00,000, அடுத்தது") == phonemize("ஒரு லட்சம், அடுத்தது")
    assert phonemize("₹100, ₹200") == phonemize("நூறு ரூபாய், இருநூறு ரூபாய்")

    assert phonemize("₹ கிடைக்கும் 5") == phonemize("கிடைக்கும் அஞ்சு")
    assert phonemize("₹, 5") == phonemize(", அஞ்சு")
    assert phonemize("₹ 500") == phonemize("ஐநூறு ரூபாய்")

    assert read_number("-5") == "மைனஸ் அஞ்சு"
    assert phonemize("-5") == phonemize("மைனஸ் அஞ்சு")
    assert phonemize("-10.30") == phonemize("மைனஸ் பத்து புள்ளி மூணு பூஜ்யம்")
    assert phonemize("வெப்பம் -5 டிகிரி") == phonemize("வெப்பம் மைனஸ் அஞ்சு டிகிரி")
    assert phonemize("−5") == phonemize("மைனஸ் அஞ்சு")
    minus = phonemize("மைனஸ்")
    for s in ("10-20", "COVID-19", "2026-05-11"):
        ph = phonemize(s)
        assert not any(ph[i:i + len(minus)] == minus for i in range(len(ph))), s


def test_empty_symbols_and_suffix_phonology():
    for text, expected in [
        ("ௐ வணக்கம்", "வணக்கம்"),
        ("வணக்கம் ௐ நன்றி", "வணக்கம் நன்றி"),
        ("வணக்கம் ௹ ௰ நன்றி", "வணக்கம் நன்றி"),
        ("வணக்கம் ா நன்றி", "வணக்கம் நன்றி"),
        ("வணக்கம் ௐ.", "வணக்கம்."),
        ("வணக்கம் ௐ", "வணக்கம்"),
    ]:
        ph = phonemize(text)
        assert ph == phonemize(expected), (text, ph)
        assert not ph or ph[0] != "<space>"
        assert not ph or ph[-1] != "<space>"
        assert not any(a == "<space>" and b == "<space>" for a, b in zip(ph, ph[1:]))

    assert " ".join(phonemize("2026-ம்")) == " ".join(phonemize("ரெண்டாயிரத்தி இருபத்தி ஆறும்"))
    assert " ".join(phonemize("2026-க்கு")) == " ".join(phonemize("ரெண்டாயிரத்தி இருபத்தி ஆறுக்கு"))
    assert " ".join(phonemize("10.30-க்கு")) == "p a t: ux <space> p u L: i <space> m u: N ux <space> p u: j y a m k: ux"
    assert words("meeting-க்கு") == [["m", "i:", "T", "i", "ng", "k:", "ux"]]
    assert words("2026-ம்")[-1] == ["a:", "R", "u", "m"]


def test_all_phones_valid_and_empty_inputs():
    text = "அஆஇஈஉஊஎஏஐஒஓஔ கஙசஞடணதநபமயரலவழளறன ஜஷஸஹ க்ஷ meeting zoo thing 12345 -5 ₹10 10.30 10,00,000 50%"
    assert set(phonemize(text)) <= set(PHONES)
    for empty in ("", "   ", "😀", "ௐ", "ௐ ௹ ௰", "ா"):
        assert phonemize(empty) == []


def test_cli():
    out = subprocess.check_output(
        [sys.executable, "-m", "uraikal.g2p", "வணக்கம்"],
        text=True,
    ).strip()
    assert out == "v a N a k: a m", out


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in tests:
        fn()
    print(f"test_g2p: {len(tests)}/{len(tests)} tests passed")


if __name__ == "__main__":
    _run_all()
