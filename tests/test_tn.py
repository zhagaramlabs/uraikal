"""S3 benchmark and tests for uraikal.tn (bidirectional Tamil text normalization).

Run: .venv/bin/python tests/test_tn.py  or  pytest tests/test_tn.py
"""
from uraikal.tn import denormalize, normalize

# ---------------------------------------------------------------------------
# S3 Benchmark Fixture: 50+ edge cases across forward (TN) and inverse (ITN)
# ---------------------------------------------------------------------------

S3_FORWARD_CASES: list[tuple[str, str, str]] = [
    # (category, written_input, expected_spoken_tamil)
    # Currency
    ("currency", "₹500", "ஐநூறு ரூபாய்"),
    ("currency", "₹ 1,50,000", "ஒரு லட்சத்தி அம்பதாயிரம் ரூபாய்"),
    ("currency", "₹45.50", "நாப்பத்தி அஞ்சு ரூபாய் அம்பது பைசா"),
    ("currency", "₹500.00", "ஐநூறு ரூபாய்"),
    ("currency", "Rs. 250", "இருநூத்தி அம்பது ரூபாய்"),
    ("currency", "INR 1,200", "ஆயிரத்தி இருநூறு ரூபாய்"),
    ("currency", "ரூ. 75", "எழுபத்தி அஞ்சு ரூபாய்"),
    ("currency", "விலை ₹999 ஆகும்", "விலை தொள்ளாயிரத்தி தொண்ணூத்தி ஒம்பது ரூபாய் ஆகும்"),
    # Integers, decimals, negatives, Tamil digits
    ("number", "2026", "ரெண்டாயிரத்தி இருபத்தி ஆறு"),
    ("number", "3.5", "மூணு புள்ளி அஞ்சு"),
    ("number", "0.05", "பூஜ்யம் புள்ளி பூஜ்யம் அஞ்சு"),
    ("number", "-5", "மைனஸ் அஞ்சு"),
    ("number", "வெப்பம் -12.5", "வெப்பம் மைனஸ் பன்னெண்டு புள்ளி அஞ்சு"),
    ("number", "௨௦௨௬", "ரெண்டாயிரத்தி இருபத்தி ஆறு"),
    # Percentages
    ("percent", "15%", "பதினஞ்சு சதவீதம்"),
    ("percent", "12.5%", "பன்னெண்டு புள்ளி அஞ்சு சதவீதம்"),
    ("percent", "100% உறுதி", "நூறு சதவீதம் உறுதி"),
    # Dates
    ("date", "15/08/2026", "பதினஞ்சு ஆகஸ்ட் ரெண்டாயிரத்தி இருபத்தி ஆறு"),
    ("date", "2026-08-15", "பதினஞ்சு ஆகஸ்ட் ரெண்டாயிரத்தி இருபத்தி ஆறு"),
    ("date", "15 Aug 2026", "பதினஞ்சு ஆகஸ்ட் ரெண்டாயிரத்தி இருபத்தி ஆறு"),
    ("date", "Aug 15, 2026", "பதினஞ்சு ஆகஸ்ட் ரெண்டாயிரத்தி இருபத்தி ஆறு"),
    ("date", "01/01/2025", "ஒண்ணு ஜனவரி ரெண்டாயிரத்தி இருபத்தி அஞ்சு"),
    ("date", "14 ஜனவரி 2026", "பதினாலு ஜனவரி ரெண்டாயிரத்தி இருபத்தி ஆறு"),
    # Times
    ("time", "10:30 AM", "காலை பத்து மணி முப்பது நிமிஷம்"),
    ("time", "7:00 AM", "காலை ஏழு மணி"),
    ("time", "2:15 PM", "மதியம் ரெண்டு மணி பதினஞ்சு நிமிஷம்"),
    ("time", "5:45 PM", "மாலை அஞ்சு மணி நாப்பத்தி அஞ்சு நிமிஷம்"),
    ("time", "9:00 PM", "இரவு ஒம்பது மணி"),
    ("time", "10.30", "பத்து மணி முப்பது நிமிஷம்"),
    ("time", "14:45", "பதினாலு மணி நாப்பத்தி அஞ்சு நிமிஷம்"),
    # Ordinals
    ("ordinal", "1st இடம்", "முதல் இடம்"),
    ("ordinal", "2nd மாடி", "ரெண்டாவது மாடி"),
    ("ordinal", "3rd வகுப்பு", "மூணாவது வகுப்பு"),
    ("ordinal", "2வது தளம்", "ரெண்டாவது தளம்"),
    ("ordinal", "10ஆம் வகுப்பு", "பத்தாம் வகுப்பு"),
    # Units
    ("unit", "5 km", "அஞ்சு கிலோமீட்டர்"),
    ("unit", "2.5 kg", "ரெண்டு புள்ளி அஞ்சு கிலோ"),
    ("unit", "500 ml", "ஐநூறு மில்லிலிட்டர்"),
    ("unit", "32°C", "முப்பத்தி ரெண்டு டிகிரி செல்சியஸ்"),
    ("unit", "4 GB", "நாலு ஜிகாபைட்"),
    ("unit", "256 MB", "இருநூத்தி அம்பத்தி ஆறு மெகாபைட்"),
    ("unit", "10 கி.மீ.", "பத்து கிலோமீட்டர்"),
    # Phone numbers
    ("phone", "9876543210", "ஒம்பது எட்டு ஏழு ஆறு அஞ்சு நாலு மூணு ரெண்டு ஒண்ணு பூஜ்யம்"),
    ("phone", "+91 98765 43210", "பிளஸ் ஒம்பது ஒண்ணு ஒம்பது எட்டு ஏழு ஆறு அஞ்சு நாலு மூணு ரெண்டு ஒண்ணு பூஜ்யம்"),
    # Abbreviations
    ("abbrev", "Dr. கலாம்", "டாக்டர் கலாம்"),
    ("abbrev", "Mr. ரவி மற்றும் Mrs. பிரியா", "மிஸ்டர் ரவி மற்றும் மிசஸ் பிரியா"),
    ("abbrev", "No. 42", "எண் நாப்பத்தி ரெண்டு"),
]

S3_INVERSE_CASES: list[tuple[str, str, str]] = [
    # (category, spoken_input, expected_written)
    # Currency
    ("currency", "ஐநூறு ரூபாய்", "₹500"),
    ("currency", "ரெண்டாயிரத்தி முன்னூறு ரூபாய்", "₹2300"),
    ("currency", "நாப்பத்தி அஞ்சு ரூபாய் அம்பது பைசா", "₹45.50"),
    ("currency", "ஒரு லட்சத்தி அம்பதாயிரம் ரூபாய்", "₹150000"),
    ("currency", "ரூபாய் ஐநூறு", "₹500"),
    ("currency", "ஐநூறு ரூபா குடுங்க", "₹500 குடுங்க"),
    ("currency", "ஆயிரம் ரூபாய்க்கு வாங்கினேன்", "₹1000-க்கு வாங்கினேன்"),
    # Percentages
    ("percent", "பதினஞ்சு சதவீதம்", "15%"),
    ("percent", "பன்னெண்டு புள்ளி அஞ்சு சதவீதம்", "12.5%"),
    ("percent", "முன்னூறுல பதினஞ்சு பெர்சென்ட்", "300ல 15%"),
    # Times
    ("time", "காலை பத்து மணி முப்பது நிமிஷம்", "10:30 AM"),
    ("time", "காலை ஏழு மணி", "7:00 AM"),
    ("time", "மாலை ஆறு மணி பதினஞ்சு நிமிஷம்", "6:15 PM"),
    ("time", "இரவு எட்டு மணி", "8:00 PM"),
    ("time", "மதியம் ரெண்டு மணி", "2:00 PM"),
    ("time", "பதினாலு மணி நாப்பத்தி அஞ்சு நிமிஷம்", "14:45"),
    ("time", "பத்து மணி", "10:00"),
    # Numbers & decimals & negatives
    ("number", "ரெண்டாயிரத்தி இருபத்தி ஆறு", "2026"),
    ("number", "மூணு புள்ளி அஞ்சு", "3.5"),
    ("number", "பூஜ்யம் புள்ளி பூஜ்யம் அஞ்சு", "0.05"),
    ("number", "மைனஸ் அஞ்சு", "-5"),
    ("number", "வெப்பம் மைனஸ் பன்னெண்டு புள்ளி அஞ்சு", "வெப்பம் -12.5"),
    # Units
    ("unit", "அஞ்சு கிலோமீட்டர்", "5 km"),
    ("unit", "ரெண்டு கிலோ", "2 kg"),
    ("unit", "ஐநூறு மில்லிலிட்டர்", "500 ml"),
    ("unit", "முப்பத்தி ரெண்டு டிகிரி செல்சியஸ்", "32°C"),
    ("unit", "நாலு ஜிகாபைட்", "4 GB"),
    ("unit", "ஐநூறு மெகாபைட்", "500 MB"),
    # Ordinals
    ("ordinal", "ரெண்டாவது தளம்", "2வது தளம்"),
    ("ordinal", "மூணாவது வகுப்பு", "3வது வகுப்பு"),
]


def score_s3_benchmark() -> dict[str, tuple[int, int]]:
    """Run the scored S3 benchmark fixture and return (passed, total) per direction."""
    fwd_pass = 0
    for cat, inp, exp in S3_FORWARD_CASES:
        got = normalize(inp)
        if got == exp:
            fwd_pass += 1
        else:
            raise AssertionError(f"[S3 forward/{cat}] {inp!r}: got {got!r}, expected {exp!r}")

    inv_pass = 0
    for cat, inp, exp in S3_INVERSE_CASES:
        got = denormalize(inp)
        if got == exp:
            inv_pass += 1
        else:
            raise AssertionError(f"[S3 inverse/{cat}] {inp!r}: got {got!r}, expected {exp!r}")

    return {
        "forward": (fwd_pass, len(S3_FORWARD_CASES)),
        "inverse": (inv_pass, len(S3_INVERSE_CASES)),
    }


def test_s3_forward_and_inverse():
    scores = score_s3_benchmark()
    fp, ft = scores["forward"]
    ip, it = scores["inverse"]
    assert fp == ft and ft >= 40
    assert ip == it and it >= 25


def test_formal_register():
    assert normalize("₹500", register="formal") == "ஐந்நூறு ரூபாய்"
    assert normalize("10:30 AM", register="formal") == "காலை பத்து மணி முப்பது நிமிடம்"
    assert normalize("Mr. ரவி மற்றும் Mrs. பிரியா", register="formal") == "திரு ரவி மற்றும் திருமதி பிரியா"
    assert normalize("2026", register="formal") == "இரண்டாயிரத்து இருபத்து ஆறு"
    try:
        normalize("10", register="invalid")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for invalid register")


def test_roundtrip_tn_itn():
    pairs = [
        "₹500",
        "₹45.50",
        "15%",
        "12.5%",
        "10:30 AM",
        "7:00 AM",
        "14:45",
        "5 km",
        "32°C",
        "4 GB",
        "2026",
        "-5",
        "2வது தளம்",
    ]
    for text in pairs:
        rt = denormalize(normalize(text))
        assert rt == text, f"roundtrip failed for {text!r}: norm={normalize(text)!r}, rt={rt!r}"


def _run_all():
    scores = score_s3_benchmark()
    test_formal_register()
    test_roundtrip_tn_itn()
    fp, ft = scores["forward"]
    ip, it = scores["inverse"]
    tot_p, tot = fp + ip, ft + it
    print(
        f"test_tn: S3 benchmark forward {fp}/{ft} ({100*fp/ft:.1f}%), "
        f"inverse {ip}/{it} ({100*ip/it:.1f}%), overall {tot_p}/{tot} ({100*tot_p/tot:.1f}%) + register & roundtrip passed"
    )


if __name__ == "__main__":
    _run_all()
