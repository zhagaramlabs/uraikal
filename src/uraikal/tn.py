"""Bidirectional Tamil Text Normalization (TN / ITN).

Forward normalization (``normalize``) converts written text — currency, integers,
decimals, percentages, dates, times, ordinals, units, phone numbers, and common
abbreviations — into spoken (or formal) Tamil words suitable for TTS frontends.

Inverse normalization (``denormalize``) converts spoken Tamil number phrases,
currency, percentages, times, and units back into compact written form for ASR
post-processing.

    >>> normalize("₹500 மற்றும் 15%")
    'ஐநூறு ரூபாய் மற்றும் பதினஞ்சு சதவீதம்'
    >>> denormalize("ஐநூறு ரூபாய் மற்றும் பதினஞ்சு சதவீதம்")
    '₹500 மற்றும் 15%'
"""
from __future__ import annotations

import re
import unicodedata
from decimal import Decimal

from uraikal.numbers import UNITS, to_digits, to_words

TAMIL_DIGITS = str.maketrans("௦௧௨௩௪௫௬௭௮௯", "0123456789")

# Formal written Tamil number tables
_FORMAL_UNITS = ["பூஜ்யம்", "ஒன்று", "இரண்டு", "மூன்று", "நான்கு", "ஐந்து", "ஆறு", "ஏழு", "எட்டு", "ஒன்பது"]
_FORMAL_TEENS = [
    "பத்து", "பதினொன்று", "பன்னிரண்டு", "பதிமூன்று", "பதினான்கு",
    "பதினைந்து", "பதினாறு", "பதினேழு", "பதினெட்டு", "பத்தொன்பது",
]
_FORMAL_TENS = {
    2: "இருபது", 3: "முப்பது", 4: "நாற்பது", 5: "ஐம்பது",
    6: "அறுபது", 7: "எழுபது", 8: "எண்பது", 9: "தொண்ணூறு",
}
_FORMAL_HUNDREDS = {
    1: "நூறு", 2: "இருநூறு", 3: "முந்நூறு", 4: "நாநூறு", 5: "ஐந்நூறு",
    6: "அறுநூறு", 7: "எழுநூறு", 8: "எண்ணூறு", 9: "தொள்ளாயிரம்",
}
_FORMAL_BIG = [(10**7, "கோடி", "கோடியே"), (10**5, "இலட்சம்", "இலட்சத்து"), (1000, "ஆயிரம்", "ஆயிரத்து")]


def _formal_comb(word: str) -> str:
    if word.endswith("று"):
        return word[:-2] + "ற்று"
    if word.endswith("து"):
        return word[:-2] + "த்து"
    if word.endswith("ம்"):
        return word[:-2] + "த்து"
    return word


def _formal_below_1000(n: int) -> str:
    h, r = divmod(n, 100)
    parts = [_formal_comb(_FORMAL_HUNDREDS[h]) if r else _FORMAL_HUNDREDS[h]] if h else []
    if r:
        t, u = divmod(r, 10)
        if r < 10:
            parts.append(_FORMAL_UNITS[r])
        elif r < 20:
            parts.append(_FORMAL_TEENS[u])
        elif u:
            parts.append(f"{_formal_comb(_FORMAL_TENS[t])} {_FORMAL_UNITS[u]}")
        else:
            parts.append(_FORMAL_TENS[t])
    return " ".join(parts)


def _to_words_formal(n: int) -> str:
    if n == 0:
        return _FORMAL_UNITS[0]
    if n < 0:
        return "மைனஸ் " + _to_words_formal(-n)
    if n >= 10**9:
        return " ".join(_FORMAL_UNITS[int(d)] for d in str(n))
    parts: list[str] = []
    for size, word, joined in _FORMAL_BIG:
        k, n = divmod(n, size)
        if k:
            lead = _formal_below_1000(k)
            if k == 1:
                parts.append(("" if word == "ஆயிரம்" else "ஒரு ") + (joined if n else word))
            elif word == "ஆயிரம்" and lead.endswith("ு"):
                parts.append(lead[:-1] + "ா" + (joined if n else word)[1:])
            else:
                parts.append(f"{lead} " + (joined if n else word))
    if n:
        parts.append(_formal_below_1000(n))
    return " ".join(parts)


def _int_to_words(n: int, register: str = "spoken") -> str:
    if register == "formal":
        return _to_words_formal(n)
    if abs(n) >= 10**9:
        prefix = "மைனஸ் " if n < 0 else ""
        return prefix + " ".join(UNITS[int(d)] for d in str(abs(n)))
    return to_words(n)


def _digit_words(digits: str, register: str = "spoken") -> str:
    table = _FORMAL_UNITS if register == "formal" else UNITS
    return " ".join(table[int(c)] for c in digits if c.isdigit())


def _num_str_to_words(s: str, register: str = "spoken") -> str:
    """Convert a numeric string (commas, decimals, optional unary minus) to Tamil words."""
    neg = s.startswith(("-", "−"))
    body = s[1:] if neg else s
    clean = body.replace(",", "")
    whole, dot, frac = clean.partition(".")
    if not whole:
        whole = "0"
    if len(whole) > 1 and whole[0] == "0":
        spoken = _digit_words(whole, register)
    else:
        spoken = _int_to_words(int(whole), register)
    if dot and frac:
        spoken += " புள்ளி " + _digit_words(frac, register)
    return f"மைனஸ் {spoken}" if neg else spoken


def _ordinal_word(n: int, suffix: str = "வது", register: str = "spoken") -> str:
    """Build a Tamil ordinal from integer n (e.g., 2 -> ரெண்டாவது, 10 + ஆம் -> பத்தாம்)."""
    base = _int_to_words(n, register)
    if suffix == "ஆம்":
        if base.endswith("ு"):
            return base[:-1] + "ாம்"
        if base.endswith(("ி", "ை")):
            return base + "யாம்"
        if base.endswith("ம்"):
            return base[:-1] + "ாம்"
        return base + "ஆம்"
    # Default: வது / ஆவது
    if base.endswith("ு"):
        return base[:-1] + "ாவது"
    if base.endswith(("ி", "ை")):
        return base + "யாவது"
    if base.endswith("ம்"):
        return base[:-1] + "ாவது"
    return base + "ஆவது"


# Month mappings (English full/abbr + Tamil names -> canonical Tamil month name)
MONTHS_BY_NUM: dict[int, str] = {
    1: "ஜனவரி", 2: "பிப்ரவரி", 3: "மார்ச்", 4: "ஏப்ரல்",
    5: "மே", 6: "ஜூன்", 7: "ஜூலை", 8: "ஆகஸ்ட்",
    9: "செப்டம்பர்", 10: "அக்டோபர்", 11: "நவம்பர்", 12: "டிசம்பர்",
}

_EN_MONTH_MAP: dict[str, int] = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}
_EN_MONTH_PAT = "|".join(sorted(_EN_MONTH_MAP, key=len, reverse=True))
_TA_MONTH_PAT = "|".join(MONTHS_BY_NUM.values())

# Forward normalization regexes
_NUM_BODY = r"\d{1,3}(?:,\d{2,3})*,\d{3}(?:\.\d+)?|\d+(?:\.\d+)?"

# 1. Phone numbers: +91 98765 43210, +91-9876543210, 98765-43210, 044-23456789, 9876543210
_PHONE_INTL_RE = re.compile(r"(?<!\d)\+(\d{1,3})[\s-]+(\d{3,5})[\s-]?(\d{5,6})(?!\d)")
_PHONE_LOCAL_RE = re.compile(r"(?<!\d)(0\d{2,4}-\d{6,8}|[6-9]\d{4}-\d{5}|[6-9]\d{9})(?!\d)")

# 2. Dates
_ISO_DATE_RE = re.compile(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)")
_DMY_DATE_RE = re.compile(r"(?<!\d)(\d{1,2})/(\d{1,2})/(\d{4})(?!\d)")
_DAY_MON_YEAR_RE = re.compile(
    rf"(?<!\d)(\d{{1,2}})\s+({_EN_MONTH_PAT}|{_TA_MONTH_PAT})\.?,?\s+(\d{{4}})(?!\d)",
    re.IGNORECASE,
)
_MON_DAY_YEAR_RE = re.compile(
    rf"\b({_EN_MONTH_PAT})\.?\s+(\d{{1,2}}),?\s+(\d{{4}})(?!\d)",
    re.IGNORECASE,
)

# 3. Currency
_CURRENCY_RE = re.compile(
    rf"(?:₹|Rs\.?|INR|ரூ\.?)\s*({_NUM_BODY})",
    re.IGNORECASE,
)

# 4. Times
_TIME_AMPM_RE = re.compile(
    r"(?<!\d)(\d{1,2})(?:[:.](\d{2}))?\s*(a\.?m\.?|p\.?m\.?)\b",
    re.IGNORECASE,
)
_TIME_COLON_RE = re.compile(r"(?<!\d)(\d{1,2}):(\d{2})(?!\d)")
_TIME_DOT_CONTEXT_RE = re.compile(
    r"(?<!\d)(\d{1,2})\.(\d{2})(?=(?:\s*மணி|-க்கு|-க்குள்))",
)
_TIME_DOT_STANDALONE_RE = re.compile(
    r"(?:(?<=^)|(?<=\s))(\d{1,2})\.(00|05|10|15|20|25|30|35|40|45|50|55)(?=$|\s|[.,?!;:])"
)

# 5. Percentages
_PERCENT_RE = re.compile(rf"((?:(?<![\w\u0B80-\u0BFF])[-−])?(?:{_NUM_BODY}))\s*%")

# 6. Ordinals
_EN_ORDINAL_RE = re.compile(r"(?<!\d)(\d+)(st|nd|rd|th)\b", re.IGNORECASE)
_TA_ORDINAL_RE = re.compile(r"(?<!\d)(\d+)-?(ஆவது|வது|ஆம்)")

# 7. Units (attached to a number)
_UNIT_MAP: dict[str, str] = {
    "km/h": "கிலோமீட்டர் ஒரு மணிக்கு",
    "kmph": "கிலோமீட்டர் ஒரு மணிக்கு",
    "°c": "டிகிரி செல்சியஸ்",
    "°f": "டிகிரி பாரன்ஹீட்",
    "°": "டிகிரி",
    "km": "கிலோமீட்டர்",
    "cm": "சென்டிமீட்டர்",
    "mm": "மில்லிமீட்டர்",
    "kg": "கிலோ",
    "mg": "மில்லிகிராம்",
    "gm": "கிராம்",
    "ml": "மில்லிலிட்டர்",
    "ltr": "லிட்டர்",
    "tb": "டெராபைட்",
    "gb": "ஜிகாபைட்",
    "mb": "மெகாபைட்",
    "kb": "கிலோபைட்",
    "கி.மீ.": "கிலோமீட்டர்",
    "கி.மீ": "கிலோமீட்டர்",
    "கி.கி.": "கிலோ",
    "கி.கி": "கிலோ",
    "மி.லி.": "மில்லிலிட்டர்",
    "மி.லி": "மில்லிலிட்டர்",
    "செ.மீ.": "சென்டிமீட்டர்",
    "செ.மீ": "சென்டிமீட்டர்",
    "மி.மீ.": "மில்லிமீட்டர்",
    "மி.மீ": "மில்லிமீட்டர்",
}
_UNIT_PAT = "|".join(re.escape(k) for k in sorted(_UNIT_MAP, key=len, reverse=True))
_NUM_UNIT_RE = re.compile(
    rf"((?:(?<![\w\u0B80-\u0BFF])[-−])?(?:{_NUM_BODY}))\s*({_UNIT_PAT})(?=$|[\s.,?!;:\-)\u0B80-\u0BFF])",
    re.IGNORECASE,
)

# 8. Common abbreviations (English + Tamil)
_ABBREV_SPOKEN: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bDr\.", re.IGNORECASE), "டாக்டர்"),
    (re.compile(r"\bMrs\.", re.IGNORECASE), "மிசஸ்"),
    (re.compile(r"\bMr\.", re.IGNORECASE), "மிஸ்டர்"),
    (re.compile(r"\bMs\.", re.IGNORECASE), "மிஸ்"),
    (re.compile(r"\bProf\.", re.IGNORECASE), "பேராசிரியர்"),
    (re.compile(r"\bNo\.", re.IGNORECASE), "எண்"),
    (re.compile(r"\bRs\.", re.IGNORECASE), "ரூபாய்"),
    (re.compile(r"கி\.மீ\.?"), "கிலோமீட்டர்"),
    (re.compile(r"செ\.மீ\.?"), "சென்டிமீட்டர்"),
    (re.compile(r"மி\.லி\.?"), "மில்லிலிட்டர்"),
    (re.compile(r"மி\.மீ\.?"), "மில்லிமீட்டர்"),
    (re.compile(r"ரூ\."), "ரூபாய்"),
    (re.compile(r"திருமதி\."), "திருமதி"),
    (re.compile(r"திரு\."), "திரு"),
]

_ABBREV_FORMAL: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bDr\.", re.IGNORECASE), "டாக்டர்"),
    (re.compile(r"\bMrs\.", re.IGNORECASE), "திருமதி"),
    (re.compile(r"\bMr\.", re.IGNORECASE), "திரு"),
    (re.compile(r"\bMs\.", re.IGNORECASE), "செல்வி"),
    (re.compile(r"\bProf\.", re.IGNORECASE), "பேராசிரியர்"),
    (re.compile(r"\bNo\.", re.IGNORECASE), "எண்"),
    (re.compile(r"\bRs\.", re.IGNORECASE), "ரூபாய்"),
    (re.compile(r"கி\.மீ\.?"), "கிலோமீட்டர்"),
    (re.compile(r"செ\.மீ\.?"), "சென்டிமீட்டர்"),
    (re.compile(r"மி\.லி\.?"), "மில்லிலிட்டர்"),
    (re.compile(r"மி\.மீ\.?"), "மில்லிமீட்டர்"),
    (re.compile(r"ரூ\."), "ரூபாய்"),
    (re.compile(r"திருமதி\."), "திருமதி"),
    (re.compile(r"திரு\."), "திரு"),
]

# 9. Standalone numbers
_STANDALONE_NUM_RE = re.compile(
    rf"(?:(?<![\w\u0B80-\u0BFF])[-−])?(?:{_NUM_BODY})"
)


def _format_time(hour: int, minute: int, ampm: str | None, register: str) -> str:
    min_unit = "நிமிடம்" if register == "formal" else "நிமிஷம்"
    prefix = ""
    if ampm:
        ap = ampm.lower().replace(".", "")
        if ap == "am":
            prefix = "நள்ளிரவு " if hour == 12 else "காலை "
        else:
            if hour == 12 or 1 <= hour <= 3:
                prefix = "மதியம் "
            elif 4 <= hour <= 6:
                prefix = "மாலை "
            else:
                prefix = "இரவு "
    h_words = _int_to_words(hour, register)
    if minute == 0:
        return f"{prefix}{h_words} மணி"
    m_words = _int_to_words(minute, register)
    return f"{prefix}{h_words} மணி {m_words} {min_unit}"


def normalize(text: str, register: str = "spoken") -> str:
    """Forward Tamil text normalization (written -> spoken/formal Tamil words).

    Handles currency (₹/Rs./INR/ரூ.), integers, decimals, percentages, dates
    (DD/MM/YYYY, YYYY-MM-DD, ``15 Aug 2026``), times (``10:30 AM``, ``10.30``,
    ``14:45``), ordinals (``1st``, ``2வது``), units (km, kg, ml, °C, GB, MB, ...),
    phone numbers, and common Tamil/English abbreviations.
    """
    if register not in ("spoken", "formal"):
        raise ValueError(f"register must be 'spoken' or 'formal', got {register!r}")

    s = unicodedata.normalize("NFC", text).replace("\u200c", "").replace("\u200d", "")
    s = s.translate(TAMIL_DIGITS)

    # 1. Phone numbers (before dates/numbers)
    def _phone_intl(m: re.Match[str]) -> str:
        cc, p1, p2 = m.group(1), m.group(2), m.group(3)
        return f"பிளஸ் {_digit_words(cc, register)} {_digit_words(p1 + p2, register)}"

    def _phone_local(m: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", m.group(1))
        return _digit_words(digits, register)

    s = _PHONE_INTL_RE.sub(_phone_intl, s)
    s = _PHONE_LOCAL_RE.sub(_phone_local, s)

    # 2. Dates
    def _iso_date(m: re.Match[str]) -> str:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            return f"{_int_to_words(d, register)} {MONTHS_BY_NUM[mo]} {_int_to_words(y, register)}"
        return m.group(0)

    def _dmy_date(m: re.Match[str]) -> str:
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            return f"{_int_to_words(d, register)} {MONTHS_BY_NUM[mo]} {_int_to_words(y, register)}"
        return m.group(0)

    def _day_mon_year(m: re.Match[str]) -> str:
        d = int(m.group(1))
        mon_raw = m.group(2)
        y = int(m.group(3))
        if not (1 <= d <= 31):
            return m.group(0)
        mon_ta = MONTHS_BY_NUM[_EN_MONTH_MAP[mon_raw.lower()]] if mon_raw.lower() in _EN_MONTH_MAP else mon_raw
        return f"{_int_to_words(d, register)} {mon_ta} {_int_to_words(y, register)}"

    def _mon_day_year(m: re.Match[str]) -> str:
        mon_ta = MONTHS_BY_NUM[_EN_MONTH_MAP[m.group(1).lower()]]
        d, y = int(m.group(2)), int(m.group(3))
        if not (1 <= d <= 31):
            return m.group(0)
        return f"{_int_to_words(d, register)} {mon_ta} {_int_to_words(y, register)}"

    s = _ISO_DATE_RE.sub(_iso_date, s)
    s = _DMY_DATE_RE.sub(_dmy_date, s)
    s = _DAY_MON_YEAR_RE.sub(_day_mon_year, s)
    s = _MON_DAY_YEAR_RE.sub(_mon_day_year, s)

    # 3. Currency (before dot-times so ₹45.50 is currency, not time)
    def _currency(m: re.Match[str]) -> str:
        raw = m.group(1).replace(",", "")
        whole, dot, frac = raw.partition(".")
        rupees = _int_to_words(int(whole), register)
        if dot and frac:
            if len(frac) == 2:
                paise = int(frac)
                if paise == 0:
                    return f"{rupees} ரூபாய்"
                return f"{rupees} ரூபாய் {_int_to_words(paise, register)} பைசா"
            return f"{_num_str_to_words(raw, register)} ரூபாய்"
        return f"{rupees} ரூபாய்"

    s = _CURRENCY_RE.sub(_currency, s)

    # 4. Percentages & Units (before dot-times so 12.30% and 10.30 km stay percent/unit)
    s = _PERCENT_RE.sub(lambda m: f"{_num_str_to_words(m.group(1), register)} சதவீதம்", s)

    def _num_unit(m: re.Match[str]) -> str:
        num_w = _num_str_to_words(m.group(1), register)
        unit_key = m.group(2).lower()
        unit_w = _UNIT_MAP.get(unit_key) or _UNIT_MAP.get(m.group(2), m.group(2))
        return f"{num_w} {unit_w}"

    s = _NUM_UNIT_RE.sub(_num_unit, s)

    # 5. Times
    def _time_ampm(m: re.Match[str]) -> str:
        h = int(m.group(1))
        mi = int(m.group(2)) if m.group(2) else 0
        if 1 <= h <= 12 and 0 <= mi <= 59:
            return _format_time(h, mi, m.group(3), register)
        return m.group(0)

    def _time_colon(m: re.Match[str]) -> str:
        h, mi = int(m.group(1)), int(m.group(2))
        if 0 <= h <= 23 and 0 <= mi <= 59:
            return _format_time(h, mi, None, register)
        return m.group(0)

    def _time_dot(m: re.Match[str]) -> str:
        h, mi = int(m.group(1)), int(m.group(2))
        if 1 <= h <= 23 and 0 <= mi <= 59:
            return _format_time(h, mi, None, register)
        return m.group(0)

    s = _TIME_AMPM_RE.sub(_time_ampm, s)
    s = _TIME_COLON_RE.sub(_time_colon, s)
    s = _TIME_DOT_CONTEXT_RE.sub(_time_dot, s)
    s = _TIME_DOT_STANDALONE_RE.sub(_time_dot, s)

    # 6. Ordinals
    def _en_ordinal(m: re.Match[str]) -> str:
        n = int(m.group(1))
        if n == 1:
            return "முதல்"
        return _ordinal_word(n, "வது", register)

    def _ta_ordinal(m: re.Match[str]) -> str:
        n = int(m.group(1))
        suf = m.group(2)
        return _ordinal_word(n, "ஆம்" if suf == "ஆம்" else "வது", register)

    s = _EN_ORDINAL_RE.sub(_en_ordinal, s)
    s = _TA_ORDINAL_RE.sub(_ta_ordinal, s)

    # 7. Common abbreviations
    abbrevs = _ABBREV_FORMAL if register == "formal" else _ABBREV_SPOKEN
    for pat, repl in abbrevs:
        s = pat.sub(repl, s)

    # 8. Remaining numbers
    s = _STANDALONE_NUM_RE.sub(lambda m: _num_str_to_words(m.group(0), register), s)

    return re.sub(r"[ \t]{2,}", " ", s).strip()


# ---------------------------------------------------------------------------
# Inverse Text Normalization (denormalize): spoken Tamil -> compact written
# ---------------------------------------------------------------------------

_DIGIT_WORD_MAP: dict[str, str] = {
    "பூஜ்யம்": "0", "ஜீரோ": "0",
    "ஒண்ணு": "1", "ஒன்று": "1", "ஒன்னு": "1",
    "ரெண்டு": "2", "இரண்டு": "2",
    "மூணு": "3", "மூன்று": "3",
    "நாலு": "4", "நான்கு": "4",
    "அஞ்சு": "5", "ஐந்து": "5", "ஐஞ்சு": "5",
    "ஆறு": "6", "ஏழு": "7", "எட்டு": "8",
    "ஒம்பது": "9", "ஒன்பது": "9",
}

_SPOKEN_ORDINALS: dict[str, str] = {
    "ஒண்ணாவது": "1வது", "முதலாவது": "1வது",
    "ரெண்டாவது": "2வது", "இரண்டாவது": "2வது",
    "மூணாவது": "3வது", "மூன்றாவது": "3வது",
    "நாலாவது": "4வது", "நான்காவது": "4வது",
    "அஞ்சாவது": "5வது", "ஐந்தாவது": "5வது",
    "ஆறாவது": "6வது", "ஏழாவது": "7வது", "எட்டாவது": "8வது",
    "ஒம்பதாவது": "9வது", "ஒன்பதாவது": "9வது", "பத்தாவது": "10வது",
}
_ORDINAL_INV_RE = re.compile(
    r"(?<![\u0B80-\u0BFF])(" + "|".join(_SPOKEN_ORDINALS) + r")(?![\u0B80-\u0BFF])"
)

# After to_digits(), spoken decimals look like "3 புள்ளி 5" or "0 புள்ளி 0 5" or "3 புள்ளி 1 4 1 5 9"
_DEC_INV_RE = re.compile(r"(\d+)\s+புள்ளி\s+((?:\d(?:\s+\d)*))")
_MINUS_INV_RE = re.compile(r"(?<![\u0B80-\u0BFF])மைனஸ்\s+(\d+(?:\.\d+)?)")

# Currency inverse
_CUR_PAISE_INV_RE = re.compile(r"(\d+)\s+(?:ரூபாய்|ரூபா)\s+(\d{1,2})\s+பைசா(?=$|[\s.,?!;:])")
_CUR_SUFFIX_INV_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s+(?:ரூபாய்|ரூபா)(?=$|[\s.,?!;:])")
_CUR_CASE_INV_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s+(?:ரூபாய்|ரூபா)(க்கு|ல|ல்|ன்னா|ஆல)(?=$|[\s.,?!;:])")
_CUR_PREFIX_INV_RE = re.compile(r"(?<![\u0B80-\u0BFF])(?:ரூபாய்|ரூபா)\s+(\d+(?:\.\d+)?)(?=$|[\s.,?!;:])")

# Percentage inverse
_PCT_INV_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s+(?:சதவீதம்|சதவிகிதம்|பெர்சென்ட்)(?=$|[\s.,?!;:])")

# Time inverse
_TIME_PERIOD_INV_RE = re.compile(
    r"(?<![\u0B80-\u0BFF])(காலை|மதியம்|மாலை|இரவு|நள்ளிரவு)\s+(\d{1,2})\s+மணி(?:\s+(\d{1,2})\s+(?:நிமிஷம்|நிமிடம்))?(?=$|[\s.,?!;:])"
)
_TIME_HM_INV_RE = re.compile(
    r"(\d{1,2})\s+மணி\s+(\d{1,2})\s+(?:நிமிஷம்|நிமிடம்)(?=$|[\s.,?!;:])"
)
_TIME_H_INV_RE = re.compile(r"(\d{1,2})\s+மணி(?=$|[\s.,?!;:])")

# Unit inverse
_UNIT_INV_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(-?\d+(?:\.\d+)?)\s+டிகிரி\s+செல்சியஸ்(?=$|[\s.,?!;:])"), r"\1°C"),
    (re.compile(r"(-?\d+(?:\.\d+)?)\s+டிகிரி\s+பாரன்ஹீட்(?=$|[\s.,?!;:])"), r"\1°F"),
    (re.compile(r"(-?\d+(?:\.\d+)?)\s+கிலோமீட்டர்(?=$|[\s.,?!;:])"), r"\1 km"),
    (re.compile(r"(-?\d+(?:\.\d+)?)\s+சென்டிமீட்டர்(?=$|[\s.,?!;:])"), r"\1 cm"),
    (re.compile(r"(-?\d+(?:\.\d+)?)\s+மில்லிமீட்டர்(?=$|[\s.,?!;:])"), r"\1 mm"),
    (re.compile(r"(-?\d+(?:\.\d+)?)\s+மில்லிலிட்டர்(?=$|[\s.,?!;:])"), r"\1 ml"),
    (re.compile(r"(-?\d+(?:\.\d+)?)\s+மில்லிகிராம்(?=$|[\s.,?!;:])"), r"\1 mg"),
    (re.compile(r"(-?\d+(?:\.\d+)?)\s+கிலோ(?:கிராம்)?(?=$|[\s.,?!;:])"), r"\1 kg"),
    (re.compile(r"(-?\d+(?:\.\d+)?)\s+(?:ஜிகாபைட்|ஜிபி)(?=$|[\s.,?!;:])"), r"\1 GB"),
    (re.compile(r"(-?\d+(?:\.\d+)?)\s+(?:மெகாபைட்|எம்பி)(?=$|[\s.,?!;:])"), r"\1 MB"),
    (re.compile(r"(-?\d+(?:\.\d+)?)\s+(?:கிலோபைட்|கேபி)(?=$|[\s.,?!;:])"), r"\1 KB"),
    (re.compile(r"(-?\d+(?:\.\d+)?)\s+(?:டெராபைட்|டிபி)(?=$|[\s.,?!;:])"), r"\1 TB"),
]


def denormalize(text: str) -> str:
    """Inverse Tamil text normalization (spoken Tamil words -> compact written form).

    Converts spoken Tamil number phrases, decimals, negatives, currency (₹),
    percentages (%), times (HH:MM / AM / PM), units (km, kg, ml, °C, GB, MB),
    and ordinals back to compact written form for ASR post-processing.
    """
    s = unicodedata.normalize("NFC", text).replace("\u200c", "").replace("\u200d", "")

    # Convert spoken Tamil numbers to digits first
    s = to_digits(s)

    # Collapse spoken decimals: "3 புள்ளி 5" -> "3.5", "0 புள்ளி 0 5" -> "0.05"
    s = _DEC_INV_RE.sub(lambda m: f"{m.group(1)}.{m.group(2).replace(' ', '')}", s)

    # Collapse unary negatives: "மைனஸ் 5" -> "-5"
    s = _MINUS_INV_RE.sub(r"-\1", s)

    # Currency: paise, suffix, case-suffixed, prefix
    s = _CUR_PAISE_INV_RE.sub(lambda m: f"₹{m.group(1)}.{int(m.group(2)):02d}", s)
    s = _CUR_SUFFIX_INV_RE.sub(r"₹\1", s)
    s = _CUR_CASE_INV_RE.sub(r"₹\1-\2", s)
    s = _CUR_PREFIX_INV_RE.sub(r"₹\1", s)

    # Percentages
    s = _PCT_INV_RE.sub(r"\1%", s)

    # Times with period (காலை / மதியம் / மாலை / இரவு / நள்ளிரவு)
    def _time_period_inv(m: re.Match[str]) -> str:
        period, h, mi = m.group(1), int(m.group(2)), int(m.group(3)) if m.group(3) else 0
        ampm = "AM" if period in ("காலை", "நள்ளிரவு") else "PM"
        return f"{h}:{mi:02d} {ampm}"

    s = _TIME_PERIOD_INV_RE.sub(_time_period_inv, s)
    s = _TIME_HM_INV_RE.sub(lambda m: f"{int(m.group(1))}:{int(m.group(2)):02d}", s)
    s = _TIME_H_INV_RE.sub(lambda m: f"{int(m.group(1))}:00", s)

    # Units
    for pat, repl in _UNIT_INV_RULES:
        s = pat.sub(repl, s)

    # Spoken ordinals
    s = _ORDINAL_INV_RE.sub(lambda m: _SPOKEN_ORDINALS[m.group(1)], s)

    return re.sub(r"[ \t]{2,}", " ", s).strip()
