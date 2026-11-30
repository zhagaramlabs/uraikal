"""Tamil numbers: number words <-> digits (spoken forms first, formal ones accepted when reading), and Tamil numerals.

to_digits:     "முன்னூறுல பதினஞ்சு பெர்சென்ட்" -> "300ல 15 பெர்சென்ட்"   (LLMs can't do sums from Tamil words)
to_words:      2300 -> "ரெண்டாயிரத்தி முன்னூறு"                          (TTS models read digits in English)
from_numerals: "௨௱௫" -> 205                                           (old texts: ௰ ௱ ௲ multiply, not place value)

Started in oosai/agent/numbers_ta.py; this is now the maintained copy.
"""
from decimal import Decimal
import re

UNITS = ["பூஜ்யம்", "ஒண்ணு", "ரெண்டு", "மூணு", "நாலு", "அஞ்சு", "ஆறு", "ஏழு", "எட்டு", "ஒம்பது"]
TEENS = ["பத்து", "பதினொண்ணு", "பன்னெண்டு", "பதிமூணு", "பதினாலு", "பதினஞ்சு", "பதினாறு", "பதினேழு", "பதினெட்டு", "பத்தொம்பது"]
TENS = {2: "இருபது", 3: "முப்பது", 4: "நாப்பது", 5: "அம்பது", 6: "அறுபது", 7: "எழுபது", 8: "எம்பது", 9: "தொண்ணூறு"}
HUNDREDS = {1: "நூறு", 2: "இருநூறு", 3: "முன்னூறு", 4: "நானூறு", 5: "ஐநூறு", 6: "அறுநூறு", 7: "எழுநூறு", 8: "எண்ணூறு", 9: "தொள்ளாயிரம்"}
BIG = [(10**7, "கோடி", "கோடியே"), (10**5, "லட்சம்", "லட்சத்தி"), (1000, "ஆயிரம்", "ஆயிரத்தி")]


def comb(word):
    """The form before another number: நூறு -> நூத்தி, இருபது -> இருபத்தி, தொள்ளாயிரம் -> தொள்ளாயிரத்தி."""
    return word[:-2] + "த்தி" if word.endswith(("று", "து", "ம்")) else word


def below_1000(n):
    h, r = divmod(n, 100)
    parts = [comb(HUNDREDS[h]) if r else HUNDREDS[h]] if h else []
    if r:
        t, u = divmod(r, 10)
        parts.append(UNITS[r] if r < 10 else TEENS[u] if r < 20 else f"{comb(TENS[t])} {UNITS[u]}" if u else TENS[t])
    return " ".join(parts)


def to_words(x):
    """A number in spoken Tamil words: whole numbers below 100 crore, decimals digit by digit."""
    d = Decimal(str(x))
    if not d.is_finite():
        raise ValueError(f"cannot convert {x!r} to Tamil words")
    if d == 0:
        return UNITS[0]
    if d < 0:
        return "மைனஸ் " + to_words(-d)
    s = f"{d:f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    whole, _, frac = s.partition(".")
    n, parts = int(whole), []
    if n >= 10**9:
        raise ValueError(f"number out of range (must be < 10**9): {x}")
    if n == 0:
        parts.append(UNITS[0])
    for size, word, joined in BIG:
        k, n = divmod(n, size)
        if k:
            lead = below_1000(k)
            if k == 1:  # ஆயிரம், ஒரு லட்சம்
                parts.append(("" if word == "ஆயிரம்" else "ஒரு ") + (joined if n else word))
            elif word == "ஆயிரம்" and lead.endswith("ு"):  # ரெண்டு + ஆயிரம் -> ரெண்டாயிரம்
                parts.append(lead[:-1] + "ா" + (joined if n else word)[1:])
            else:
                parts.append(f"{lead} " + (joined if n else word))
    if n:
        parts.append(below_1000(n))
    words = " ".join(parts)
    return words + (" புள்ளி " + " ".join(UNITS[int(c)] for c in frac) if frac else "")


# Reading: morphemes that can start at the front of a word, as (regex, value, multiplies?).
_M = []
for i, w in enumerate(UNITS[1:], 1):
    _M.append((w, i, False))
for i, w in enumerate(TEENS, 10):
    _M.append((w, i, False))
for t, w in TENS.items():
    _M += [(w, t * 10, False), (w[:-2] + "த்(?:தி|து)", t * 10, False)]
for h, w in HUNDREDS.items():  # நூத்தி or நூத்து, and the formal நூற்று
    _M += [(w, h * 100, False), (comb(w)[:-1] + "[ிு]", h * 100, False)]
    if w.endswith("று"):
        _M.append((w[:-2] + "ற்று", h * 100, False))
_M += [  # formal and other spoken variants
    ("பூஜ்யம்|ஜீரோ", 0, False), ("ஒன்று|ஒன்னு|ஒரு", 1, False), ("இரண்டு", 2, False), ("மூன்று", 3, False), ("நான்கு", 4, False),
    ("ஐந்து|ஐஞ்சு", 5, False), ("ஒன்பது", 9, False), ("பதினொன்று|பதினொன்னு", 11, False), ("பன்னிரண்டு|பனிரெண்டு", 12, False),
    ("பதின்மூன்று", 13, False), ("பதினான்கு", 14, False), ("பதினைந்து|பதினைஞ்சு", 15, False), ("பத்தொன்பது", 19, False),
    ("நாற்பது", 40, False), ("ஐம்பது", 50, False), ("எண்பது", 80, False),
    ("நாற்பத்(?:தி|து)", 40, False), ("ஐம்பத்(?:தி|து)", 50, False), ("எண்பத்(?:தி|து)", 80, False),
    ("முந்நூறு|முந்நூற்று", 300, False), ("நாநூறு|நாநூற்று", 400, False), ("ஐந்நூறு|ஐந்நூற்று", 500, False),
    ("தொண்ணூற்று", 90, False), ("அஞ்ஞூறு", 500, False),
    ("ஆயிர(?:ம்|த்தி|த்து)", 1000, True), ("(?<=ா)யிர(?:ம்|த்தி|த்து)", 1000, True),
    ("இ?லட்ச(?:ம்|த்தி|த்து)", 10**5, True), ("கோடி(?:யே)?", 10**7, True),
]
# Before யிரம் a final உ becomes ஆ: ரெண்டு -> ரெண்டாயிரம், இரண்டு -> இரண்டாயிரம்.
_M += [(w[:-1] + "ா(?=யிர)", v, False) for p, v, mult in list(_M) if not mult and not set(p) & set("([?")
       for w in p.split("|") if w.endswith("ு")]
_M += [("ஓரா(?=யிர)", 1, False), ("மூவா(?=யிர)", 3, False), ("ஐயா(?=யிர)", 5, False)]
_M = [(re.compile(p), v, m) for p, v, m in _M]
# A number word ending in த்து or ற்று fuses with a vowel-initial one: the consonant doubles and takes the vowel
# (இருபத்து + இரண்டு -> இருபத்திரண்டு, தொண்ணூற்று + ஒன்பது -> தொண்ணூற்றொன்பது). Rows: vowel, its sign, what follows.
_FUSED = [("அ", "", "ஞ்ச|ஞ்ஞ|ம்ப|றுப|றுந"), ("ஆ", "ா", "ற[ுா]"), ("இ", "ி", "ரண்ட|ருப|ருந"), ("எ", "ெ", "ட்ட|ண்ப|ண்ணூ|ம்ப|ழுப|ழுந"),
          ("ஏ", "ே", "ழ[ுா]"), ("ஐ", "ை", "ந்த|ஞ்ச|ம்ப|ந்ந|நூ|யா"), ("ஒ", "ொ", "ன்று|ன்னு|ண்ணு|ன்ப|ம்ப|ரு"), ("ஓ", "ோ", "ரா")]
_FUSED = [(re.compile(f"([தற])்\\1{sign}(?={rest})"), f"\\1்\\1ு{vowel}") for vowel, sign, rest in _FUSED]
SUFFIX = re.compile(r"(?:ல|ல்|லே|க்கு|ஆல|னா|ன்னா|ம்)?[.,!?;:\"'()]*$")


def _read_word(word):
    """Morphemes covering the front of a word, if the rest is only a case ending or punctuation.
    A word that doesn't read as it is is tried again with its fused numbers split (see _FUSED)."""
    split = word
    for pattern, unfused in _FUSED:
        split = pattern.sub(unfused, split)
    for w in dict.fromkeys((word, split)):
        pos, out = 0, []
        while True:
            best = max(((m.match(w, pos), v, mult) for m, v, mult in _M), key=lambda c: c[0].end() if c[0] else -1)
            if not best[0] or best[0].end() == pos:
                break
            out.append((best[1], best[2]))
            pos = best[0].end()
        if out and SUFFIX.fullmatch(w[pos:]):
            return out, w[pos:]
    return None, word


def _value(morphemes):
    total = cur = 0
    for v, mult in morphemes:
        if mult:
            total, cur = total + (cur or 1) * v, 0
        else:
            cur += v
    return total + cur


def _rank(v):
    """(rank, max_next_rank) for a non-multiplier morpheme value."""
    if v >= 100:
        return 3, 2
    if v >= 20:
        return 2, 1
    if v >= 10:
        return 2, 0
    return 1, 0


def _valid_seq(morphemes):
    """Whether a morpheme sequence forms one Tamil number (descending place values and multipliers)."""
    if not morphemes:
        return False
    if any(v == 0 for v, _ in morphemes):
        return len(morphemes) == 1
    last_mult, max_next = None, 3
    for v, mult in morphemes:
        if mult:
            if last_mult is not None and v >= last_mult:
                return False
            last_mult, max_next = v, 3
        else:
            rank, next_allowed = _rank(v)
            if rank > max_next:
                return False
            max_next = next_allowed
    return True


def to_digits(text):
    """Replace runs of Tamil number words with digits, preserving whitespace and the last word's case ending."""
    out, run, raw, pending_sep = [], [], [], ""

    def flush(rest=""):
        nonlocal run, raw, pending_sep
        if run:
            if len(raw) == 1 and raw[0] == "ஒரு" + rest:
                out.append(raw[0])
            else:
                out.append(f"{_value(run)}{rest}")
            run, raw = [], []
        if pending_sep:
            out.append(pending_sep)
            pending_sep = ""

    for idx, tok in enumerate(re.split(r"(\s+)", text)):
        if idx % 2 == 1:  # whitespace separator
            if run and not ("\n" in tok or "\r" in tok or "\t" in tok):
                pending_sep = tok
            else:
                flush()
                out.append(tok)
            continue
        if not tok:
            continue
        morphemes, rest = _read_word(tok)
        if morphemes and _valid_seq(morphemes):
            if run and _valid_seq(run + morphemes):
                run += morphemes
                raw.append(tok)
                pending_sep = ""
            else:
                flush()
                run, raw = list(morphemes), [tok]
            if rest:  # a case ending or punctuation closes the number
                flush(rest)
            continue
        flush()
        out.append(tok)
    flush()
    return "".join(out)


_NUM = r"\d{1,3}(?:,\d{2,3})*,\d{3}(?:\.\d+)?|\d+(?:\.\d+)?"
_SPEAK_RE = re.compile(rf"(?:(?<=^)|(?<=\s))-(?:{_NUM})|(?:{_NUM})")


def speak_digits(text):
    """Digits in a reply as Tamil words, for the TTS (numbers of a billion or more are left alone).
    Grouping commas, Indian (1,50,000) or Western (150,000), belong to the number."""
    def words(m):
        s = m.group().replace(",", "")
        d = Decimal(s)
        return to_words(d) if abs(d) < 10**9 else m.group()
    return _SPEAK_RE.sub(words, text)


_DIGIT = {c: i for i, c in enumerate("௦௧௨௩௪௫௬௭௮௯")}
_UNIT = {"௰": 10, "௱": 100}


def from_numerals(s: str) -> int:
    """Read a number in Tamil numerals: place value (௨௦௨௬ = 2026) or the older system,
    where ௰ (10), ௱ (100) and ௲ (1000) multiply the digit before them (௨௱௫ = 205, ௰௲ = 10,000)."""
    if any(c not in _DIGIT and c not in "௰௱௲" for c in s) or not s:
        raise ValueError(f"not a Tamil numeral: {s!r}")
    if not any(c in "௰௱௲" for c in s):
        return int("".join(str(_DIGIT[c]) for c in s))
    total = section = 0
    digit = last_unit = None
    seen_thousand = False
    for c in s:
        if c in _DIGIT:
            if c == "௦":
                raise ValueError(f"zero digit in multiplicative Tamil numeral: {s!r}")
            if digit is not None:
                raise ValueError(f"two digits in a row in {s!r}")
            digit = _DIGIT[c]
        elif c in _UNIT:
            u = _UNIT[c]
            if last_unit is not None and u >= last_unit:
                raise ValueError(f"non-descending units in {s!r}")
            section, digit, last_unit = section + (1 if digit is None else digit) * u, None, u
        else:  # ௲
            if seen_thousand:
                raise ValueError(f"repeated ௲ in {s!r}")
            mult = section + (digit if digit is not None else 0)
            total += (1 if section == 0 and digit is None else mult) * 1000
            section, digit, last_unit, seen_thousand = 0, None, None, True
    return total + section + (digit or 0)
