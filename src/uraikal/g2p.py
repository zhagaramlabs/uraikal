"""Tamil Grapheme-to-Phoneme (G2P) engine: 74-phone inventory for Tamil, English, and numbers.

    python -m uraikal.g2p "வணக்கம்"
    python -m uraikal.g2p "நான் meeting-க்கு 10.30-க்கு வருவேன்"

Ported from Kuyil's text frontend:
- Tamil script is converted by rule: letters, positional stop voicing (between vowels and
  after nasals/sonorants), doubled consonants (geminates), ற்ற -> tr, ன்ற -> dr,
  word-final reduced u (ux), Aytham (ஃப -> f, ஃஜ -> z), and Grantha letters.
- Numbers are read as spoken Tamil via ``uraikal.numbers``.
- Latin-script English uses ``cmudict`` if installed, falling back to a built-in
  zero-dependency Tamil-English lexicon + rule-based letter-to-sound engine.
"""
from __future__ import annotations

import json
import re
import sys
import unicodedata
from collections import Counter

from uraikal.numbers import UNITS, to_words

SPECIAL = ["<pad>", "<bos>", "<eos>", "<space>", ".", ",", "?", "!", ";", ":"]
VOWELS = ["a", "a:", "i", "i:", "u", "u:", "e", "e:", "o", "o:", "ai", "au", "ux"]
CONSONANTS = [
    "k", "g", "x", "ng", "c", "j", "s", "ny", "T", "D", "N", "t", "d", "dh", "n",
    "p", "b", "m", "y", "r", "l", "v", "zh", "L", "R", "tr", "dr", "sh", "h", "f", "z",
]

INDEPENDENT = {
    "அ": "a", "ஆ": "a:", "இ": "i", "ஈ": "i:", "உ": "u", "ஊ": "u:",
    "எ": "e", "ஏ": "e:", "ஐ": "ai", "ஒ": "o", "ஓ": "o:", "ஔ": "au",
}
SIGN = {
    "ா": "a:", "ி": "i", "ீ": "i:", "ு": "u", "ூ": "u:",
    "ெ": "e", "ே": "e:", "ை": "ai", "ொ": "o", "ோ": "o:", "ௌ": "au",
}
LETTER = {
    "க": "k", "ங": "ng", "ச": "c", "ஞ": "ny", "ட": "T", "ண": "N",
    "த": "t", "ந": "n", "ப": "p", "ம": "m", "ய": "y", "ர": "r",
    "ல": "l", "வ": "v", "ழ": "zh", "ள": "L", "ற": "R", "ன": "n",
    "ஜ": "j", "ஷ": "sh", "ஶ": "sh", "ஸ": "s", "ஹ": "h",
}
GEMINATES = [p + ":" for p in dict.fromkeys(LETTER.values()) if p != "R"]  # ற்ற is "tr"
PHONES = SPECIAL + VOWELS + CONSONANTS + GEMINATES  # 74 phones
SYMBOLS = PHONES  # alias kept for Kuyil compatibility
PULLI, AYTHAM = "்", "ஃ"

# (after a nasal, between vowels)
STOP = {
    "k": ("g", "x"),
    "c": ("j", "s"),
    "T": ("D", "D"),
    "t": ("d", "dh"),
    "p": ("b", "b"),
}
NASAL = {"ng", "ny", "N", "n", "m"}
SONORANT = NASAL | {"y", "r", "l", "v", "zh", "L"}
_VOWEL_SET = set(VOWELS)

# ARPAbet -> Tamil-English phone set (retroflex T/D, v=w)
ARPA = {
    "AA": ["a:"], "AE": ["e"], "AH": ["a"], "AO": ["a:"], "AW": ["au"],
    "AY": ["ai"], "EH": ["e"], "ER": ["a", "r"], "EY": ["e:"], "IH": ["i"],
    "IY": ["i:"], "OW": ["o:"], "OY": ["a:", "y"], "UH": ["u"], "UW": ["u:"],
    "B": ["b"], "CH": ["c"], "D": ["D"], "DH": ["d"], "F": ["f"], "G": ["g"],
    "HH": ["h"], "JH": ["j"], "K": ["k"], "L": ["l"], "M": ["m"], "N": ["n"],
    "NG": ["ng"], "P": ["p"], "R": ["r"], "S": ["s"], "SH": ["sh"], "T": ["T"],
    "TH": ["t"], "V": ["v"], "W": ["v"], "Y": ["y"], "Z": ["z"], "ZH": ["sh"],
}

# English letter names in Tamil-English phones (for acronyms like CPU, UPI, AI)
_LETTER_NAMES: dict[str, list[str]] = {
    "a": ["e:"], "b": ["b", "i:"], "c": ["s", "i:"], "d": ["D", "i:"],
    "e": ["i:"], "f": ["e", "f"], "g": ["j", "i:"], "h": ["e:", "c"],
    "i": ["ai"], "j": ["j", "e:"], "k": ["k", "e:"], "l": ["e", "l"],
    "m": ["e", "m"], "n": ["e", "n"], "o": ["o:"], "p": ["p", "i:"],
    "q": ["k", "y", "u:"], "r": ["a:", "r"], "s": ["e", "s"], "t": ["T", "i:"],
    "u": ["y", "u:"], "v": ["v", "i:"], "w": ["D", "a", "b", "a", "l", "y", "u:"],
    "x": ["e", "k", "s"], "y": ["v", "ai"], "z": ["z", "i:"],
}

# Compact lexicon of common English words in Tamil code-switching (used when cmudict is absent)
_EN_LEXICON: dict[str, list[str]] = {
    "a": ["a"], "an": ["e", "n"], "and": ["e", "n", "D"], "are": ["a:", "r"],
    "audio": ["a:", "D", "i:", "o:"], "bank": ["b", "e", "ng", "k"],
    "bus": ["b", "a", "s"], "call": ["k", "a:", "l"], "car": ["k", "a:", "r"],
    "check": ["c", "e", "k"], "class": ["k", "l", "a:", "s"],
    "code": ["k", "o:", "D"], "college": ["k", "a:", "l", "i", "j"],
    "computer": ["k", "a", "m", "p", "y", "u:", "T", "a", "r"],
    "covid": ["k", "o:", "v", "i", "D"], "data": ["D", "e:", "T", "a"],
    "date": ["D", "e:", "T"], "day": ["D", "e:"], "doctor": ["D", "a:", "k", "T", "a", "r"],
    "email": ["i:", "m", "e:", "l"], "english": ["i", "ng", "g", "l", "i", "sh"],
    "evening": ["i:", "v", "n", "i", "ng"], "file": ["f", "ai", "l"],
    "for": ["f", "a:", "r"], "from": ["f", "r", "a", "m"],
    "good": ["g", "u", "D"], "hello": ["h", "a", "l", "o:"],
    "home": ["h", "o:", "m"], "hospital": ["h", "a:", "s", "p", "i", "T", "a", "l"],
    "hotel": ["h", "o:", "T", "e", "l"], "hour": ["au", "a", "r"],
    "in": ["i", "n"], "india": ["i", "n", "D", "i:", "a"],
    "internet": ["i", "n", "T", "a", "r", "n", "e", "T"], "is": ["i", "z"],
    "it": ["i", "T"], "job": ["j", "a:", "b"], "link": ["l", "i", "ng", "k"],
    "live": ["l", "ai", "v"], "login": ["l", "a:", "g", "i", "n"],
    "mail": ["m", "e:", "l"], "meeting": ["m", "i:", "T", "i", "ng"],
    "message": ["m", "e", "s", "i", "j"], "minute": ["m", "i", "n", "i", "T"],
    "mobile": ["m", "o:", "b", "ai", "l"], "model": ["m", "a:", "D", "a", "l"],
    "morning": ["m", "a:", "r", "n", "i", "ng"], "movie": ["m", "u:", "v", "i:"],
    "name": ["n", "e:", "m"], "news": ["n", "y", "u:", "z"],
    "night": ["n", "ai", "T"], "no": ["n", "o:"], "number": ["n", "a", "m", "b", "a", "r"],
    "of": ["a", "v"], "office": ["a:", "f", "i", "s"], "ok": ["o:", "k", "e:"],
    "okay": ["o:", "k", "e:"], "on": ["a:", "n"], "one": ["v", "a", "n"],
    "online": ["a:", "n", "l", "ai", "n"], "open": ["o:", "p", "a", "n"],
    "order": ["a:", "r", "D", "a", "r"], "page": ["p", "e:", "j"],
    "password": ["p", "e", "s", "v", "a", "r", "D"], "percent": ["p", "a", "r", "s", "e", "n", "T"],
    "phone": ["f", "o:", "n"], "photo": ["f", "o:", "T", "o:"],
    "plan": ["p", "l", "e", "n"], "please": ["p", "l", "i:", "z"],
    "police": ["p", "a", "l", "i:", "s"], "post": ["p", "o:", "s", "T"],
    "price": ["p", "r", "ai", "s"], "project": ["p", "r", "a:", "j", "e", "k", "T"],
    "ready": ["r", "e", "D", "i:"], "report": ["r", "i", "p", "a:", "r", "T"],
    "road": ["r", "o:", "D"], "room": ["r", "u:", "m"], "rupee": ["r", "u:", "p", "i:"],
    "school": ["s", "k", "u:", "l"], "search": ["s", "a", "r", "c"],
    "send": ["s", "e", "n", "D"], "server": ["s", "a", "r", "v", "a", "r"],
    "share": ["sh", "e", "r"], "shop": ["sh", "a:", "p"], "sir": ["s", "a", "r"],
    "sorry": ["s", "a:", "r", "i:"], "start": ["s", "T", "a:", "r", "T"],
    "station": ["s", "T", "e:", "sh", "a", "n"], "status": ["s", "T", "e:", "T", "a", "s"],
    "stop": ["s", "T", "a:", "p"], "store": ["s", "T", "a:", "r"],
    "super": ["s", "u:", "p", "a", "r"], "system": ["s", "i", "s", "T", "a", "m"],
    "table": ["T", "e:", "b", "a", "l"], "tamil": ["T", "e", "m", "i", "l"],
    "team": ["T", "i:", "m"], "test": ["T", "e", "s", "T"], "text": ["T", "e", "k", "s", "T"],
    "thank": ["t", "e", "ng", "k"], "thanks": ["t", "e", "ng", "k", "s"],
    "the": ["d", "a"], "thing": ["t", "i", "ng"], "ticket": ["T", "i", "k", "i", "T"],
    "time": ["T", "ai", "m"], "to": ["T", "u:"], "today": ["T", "u", "D", "e:"],
    "tomorrow": ["T", "u", "m", "a:", "r", "o:"], "train": ["T", "r", "e:", "n"],
    "two": ["T", "u:"], "update": ["a", "p", "D", "e:", "T"], "use": ["y", "u:", "z"],
    "user": ["y", "u:", "z", "a", "r"], "video": ["v", "i", "D", "i:", "o:"],
    "voice": ["v", "a:", "y", "s"], "water": ["v", "a:", "T", "a", "r"],
    "week": ["v", "i:", "k"], "welcome": ["v", "e", "l", "k", "a", "m"],
    "work": ["v", "a", "r", "k"], "world": ["v", "a", "r", "l", "D"],
    "year": ["y", "i", "r"], "yes": ["y", "e", "s"], "you": ["y", "u:"],
    "zero": ["z", "i:", "r", "o:"], "zoo": ["z", "u:"],
}

_cmu: dict | None = None
_cmu_checked: bool = False


def _load_cmu() -> dict | None:
    """Load optional cmudict if installed; returns None otherwise."""
    global _cmu, _cmu_checked
    if not _cmu_checked:
        _cmu_checked = True
        try:
            import cmudict  # type: ignore[import-not-found]
            _cmu = cmudict.dict()
        except Exception:
            _cmu = None
    return _cmu


def read_number(s: str) -> str:
    """Read digits as spoken Tamil via ``uraikal.numbers``; long unformatted strings and leading zeros digit by digit."""
    neg = s[:1] in ("-", "−")
    body = s[1:] if neg else s
    has_comma = "," in body
    clean = body.replace(",", "")
    whole, dot, frac = clean.partition(".")
    if (not has_comma and len(whole) >= 7) or (len(whole) > 1 and whole[0] == "0") or int(whole) >= 10**10:
        spoken = " ".join(UNITS[int(d)] if d.isdigit() else "புள்ளி" for d in clean)
    else:
        spoken = to_words(int(whole))
        if dot and frac:
            spoken += " புள்ளி " + " ".join(UNITS[int(d)] for d in frac)
    return f"மைனஸ் {spoken}" if neg else spoken


def tamil_word(w: str, stats: Counter | None = None, prefix: list[str] | None = None) -> list[str]:
    """Convert a single Tamil-script word to its phone sequence."""
    segs: list[tuple[str, bool]] = []  # (phone, is_vowel)
    i = 0
    while i < len(w):
        ch = w[i]
        if ch in LETTER:
            segs.append((LETTER[ch], False))
            nxt = w[i + 1] if i + 1 < len(w) else ""
            if nxt in SIGN:
                segs.append((SIGN[nxt], True))
                i += 1
            elif nxt == PULLI:
                i += 1
            else:
                segs.append(("a", True))
        elif ch in INDEPENDENT:
            segs.append((INDEPENDENT[ch], True))
        elif ch == AYTHAM:
            segs.append((AYTHAM, False))
        elif stats is not None:
            stats["unknown_chars"] += 1
        i += 1

    nvowels = sum(v for _, v in segs) + (sum(p in _VOWEL_SET for p in prefix) if prefix else 0)
    out: list[str] = []
    skip = False
    for j, (p, is_vowel) in enumerate(segs):
        if skip:
            skip = False
            continue
        prev = out[-1] if out else (prefix[-1] if prefix else None)
        nxt = segs[j + 1] if j + 1 < len(segs) else None
        if is_vowel:
            out.append("ux" if p == "u" and nxt is None and nvowels > 1 else p)
        elif p == AYTHAM:
            skip = bool(nxt) and nxt[0] in ("p", "j")  # ஃப = f, ஃஜ = z
            out.append({"p": "f", "j": "z"}[nxt[0]] if skip else "h")
        elif nxt == (p, False):
            out.append("tr" if p == "R" else p + ":")
            skip = True
        elif p == "R" and prev == "n":
            out.append("dr")  # ன்ற
        elif p in STOP:
            voiced, between = STOP[p]
            if prev is None:
                out.append(p)
            elif prev in NASAL:
                native = p not in ("c", "T") or prev == {"c": "ny", "T": "N"}[p]  # ன்ச, ன்ட are loans
                out.append(voiced if native else ("s" if p == "c" else p))
            elif prev in SONORANT:
                out.append("s" if p == "c" else voiced)
            elif prev in _VOWEL_SET and nxt and nxt[1]:
                out.append(between)
            else:
                out.append(p)
        else:
            out.append(p)
    return out


_EN_RULES: list[tuple[str, list[str]]] = [
    ("tion", ["sh", "a", "n"]),
    ("sion", ["sh", "a", "n"]),
    ("igh", ["ai"]),
    ("tch", ["c"]),
    ("sch", ["s", "k"]),
    ("ph", ["f"]),
    ("sh", ["sh"]),
    ("ch", ["c"]),
    ("th", ["t"]),
    ("ng", ["ng"]),
    ("ck", ["k"]),
    ("qu", ["k", "v"]),
    ("wh", ["v"]),
    ("ee", ["i:"]),
    ("ea", ["i:"]),
    ("oo", ["u:"]),
    ("ou", ["au"]),
    ("ow", ["o:"]),
    ("ai", ["e:"]),
    ("ay", ["e:"]),
    ("oi", ["a:", "y"]),
    ("oy", ["a:", "y"]),
    ("au", ["a:"]),
    ("aw", ["a:"]),
    ("ie", ["i:"]),
    ("ei", ["e:"]),
]

_EN_SINGLE: dict[str, list[str]] = {
    "a": ["e"], "b": ["b"], "c": ["k"], "d": ["D"], "e": ["e"], "f": ["f"],
    "g": ["g"], "h": ["h"], "i": ["i"], "j": ["j"], "k": ["k"], "l": ["l"],
    "m": ["m"], "n": ["n"], "o": ["o:"], "p": ["p"], "q": ["k"], "r": ["r"],
    "s": ["s"], "t": ["T"], "u": ["u"], "v": ["v"], "w": ["v"], "x": ["k", "s"],
    "y": ["y"], "z": ["z"],
}


def _english_rule_fallback(word: str) -> list[str]:
    """Rule-based English grapheme-to-phone fallback mapped to the 74-phone inventory."""
    w = word.lower().replace("'", "")
    if not w:
        return []
    out: list[str] = []
    i = 0
    n = len(w)
    while i < n:
        # Silent final 'e' after a consonant in multi-letter words with another vowel
        if i == n - 1 and w[i] == "e" and n > 2 and any(ch in "aeiouy" for ch in w[:-1]):
            break
        matched = False
        for pat, ph in _EN_RULES:
            if w.startswith(pat, i):
                out.extend(ph)
                i += len(pat)
                matched = True
                break
        if matched:
            continue
        ch = w[i]
        # Skip duplicate consonants (e.g., tt -> T, ll -> l, ss -> s)
        if i + 1 < n and w[i + 1] == ch and ch not in "aeiou":
            i += 1
        # Soft c / g before e, i, y
        nxt = w[i + 1] if i + 1 < n else ""
        if ch == "c" and nxt in "eiy":
            out.append("s")
        elif ch == "g" and nxt in "eiy":
            out.append("j")
        elif ch == "y" and i == n - 1 and n > 2:
            out.append("i:")
        elif ch in _EN_SINGLE:
            out.extend(_EN_SINGLE[ch])
        i += 1
    return out


def english_word(w: str, stats: Counter | None = None) -> list[str]:
    """Convert a Latin-script English word to Tamil-English phones.

    Uses ``cmudict`` if installed; otherwise checks the built-in lexicon, spells out
    short all-caps acronyms letter-by-letter, and falls back to rule-based G2P.
    """
    key = w.lower()
    cmu = _load_cmu()
    if cmu is not None:
        if key in cmu:
            arpa = cmu[key][0]
            return [p for a in arpa for p in ARPA[a.rstrip("012")]]
        acronym = w.isupper() and len(w) <= 5
        if stats is not None:
            stats["acronyms" if acronym else "fallback_words"] += 1
        if acronym:
            return [p for ch in key if ch in _LETTER_NAMES for p in _LETTER_NAMES[ch]]
        return _english_rule_fallback(w)

    # Zero-dependency path (cmudict not installed)
    acronym = w.isupper() and 2 <= len(w) <= 5 and key not in _EN_LEXICON
    if acronym:
        if stats is not None:
            stats["acronyms"] += 1
        return [p for ch in key if ch in _LETTER_NAMES for p in _LETTER_NAMES[ch]]
    if key in _EN_LEXICON:
        return list(_EN_LEXICON[key])
    if len(key) == 1 and key in _LETTER_NAMES:
        return list(_LETTER_NAMES[key])
    if stats is not None:
        stats["fallback_words"] += 1
    return _english_rule_fallback(w)


TOKEN = re.compile(
    r"(?P<num>(?:(?<![\w\u0B80-\u0BFF])[-−])?\d+(?:,\d+)*(?:\.\d+)?)"
    r"|(?P<ta>[஀-௿]+)|(?P<en>[A-Za-z]+(?:'[A-Za-z]+)?)"
    r"|(?P<sp>\s+)|(?P<p>[.,?!;:।])|(?P<cur>₹)|(?P<pct>%)|(?P<other>.)"
)


def words(text: str, stats: Counter | None = None) -> list[list[str] | str]:
    """Convert text to a list of word phone-lists and break tokens (``<space>`` or punctuation)."""
    text = unicodedata.normalize("NFC", text).replace("\u200c", "").replace("\u200d", "")
    text = text.translate({0x0BE6 + d: str(d) for d in range(10)})  # Tamil digits
    out: list[list[str] | str] = []
    money = False
    attach = False

    def space() -> None:
        if out and isinstance(out[-1], list):
            out.append("<space>")

    for m in TOKEN.finditer(text):
        kind, s = m.lastgroup, m.group()
        if kind == "num":
            spoken = read_number(s).split() + (["ரூபாய்"] if money else [])
            money = False
            added = False
            for w in spoken:
                phones = tamil_word(w, stats)
                if not phones:
                    continue
                if added:
                    out.append("<space>")
                out.append(phones)
                added = True
            attach = added
            if stats is not None:
                stats["numbers"] += 1
        elif kind == "ta":
            money = False
            if attach and out and isinstance(out[-1], list):
                prefix = out[-1][:-1] + ["u"] if out[-1][-1] == "ux" else out[-1]
                phones = tamil_word(s, stats, prefix=prefix)
                if phones:
                    out[-1] = prefix + phones
                    if stats is not None:
                        stats["tamil_words"] += 1
            else:
                phones = tamil_word(s, stats)
                if phones:
                    out.append(phones)
                    attach = True
                    if stats is not None:
                        stats["tamil_words"] += 1
        elif kind == "en":
            money = False
            phones = english_word(s, stats)
            if phones:
                out.append(phones)
                attach = True
                if stats is not None:
                    stats["latin_words"] += 1
        elif kind == "sp":
            attach = False
            space()
        elif kind == "p":
            money = False
            attach = False
            if out and out[-1] == "<space>":
                out.pop()
            out.append("." if s == "।" else s)
        elif kind == "cur":
            money = True
            attach = False
        elif kind == "pct":
            money = False
            space()
            out.append(tamil_word("சதவீதம்", stats))
            attach = True
        else:
            money = False
            if s != "-":
                attach = False
                if stats is not None:
                    stats["unknown_chars"] += 1
    while out and out[-1] == "<space>":
        out.pop()
    return out


def phonemize_word(word: str, stats: Counter | None = None) -> list[str]:
    """Convert a single word (Tamil, English, number, or hyphenated suffix like ``meeting-க்கு``) to phones."""
    w = unicodedata.normalize("NFC", word.strip()).replace("\u200c", "").replace("\u200d", "")
    if not w:
        return []
    # Fast path for a pure Tamil word
    if all("\u0B80" <= c <= "\u0BFF" for c in w) and not any("\u0BE6" <= c <= "\u0BEF" for c in w):
        return tamil_word(w, stats)
    # Fast path for a pure ASCII Latin word
    if w.isascii() and w.replace("'", "").isalpha():
        return english_word(w, stats)
    return [p for p in phonemize(w, stats) if p != "<space>"]


def phonemize(text: str, stats: Counter | None = None) -> list[str]:
    """Convert text to phones from ``PHONES``, with ``<space>`` between words and punctuation kept."""
    return [p for w in words(text, stats) for p in (w if isinstance(w, list) else [w])]


def coverage(path: str) -> None:
    """Print G2P coverage statistics for a JSONL or JSON text corpus."""
    with open(path, encoding="utf-8") as f:
        if path.endswith(".jsonl"):
            groups = {path: [json.loads(line)["text"] for line in f]}
        else:
            groups = json.load(f)
    for name, texts in groups.items():
        st: Counter = Counter()
        for t in texts:
            phonemize(t, st)
        total = st["tamil_words"] + st["latin_words"] + st["numbers"]
        print(json.dumps({
            "set": name, "texts": len(texts), **st,
            "fallback_pct": round(100 * st["fallback_words"] / max(total, 1), 3),
        }, ensure_ascii=False))


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    if not args:
        print("usage: python -m uraikal.g2p TEXT | --coverage PATH...", file=sys.stderr)
        sys.exit(2)
    if args[0] == "--coverage":
        for p in args[1:]:
            coverage(p)
    else:
        print(" ".join(phonemize(" ".join(args))))


if __name__ == "__main__":
    main()
