"""'One Sound, Two Scripts' Phonetic Bridge for Tamil script and romanized Tanglish.

Maps both Tamil script (``நான் வரேன்``, ``வணக்கம்``, ``தமிழ்``) and romanized
Tanglish (``naan varen``, ``vanakkam``, ``thamizh``) into a shared canonical
Tamil phonetic sequence, enabling script-agnostic phonetic comparison and search.

    >>> to_shared_phones("வணக்கம்") == to_shared_phones("vanakkam")
    True
    >>> cross_script_similarity("வணக்கம்", "vanakkam")
    1.0
"""
from __future__ import annotations

import re
import unicodedata

from uraikal.g2p import VOWELS as _G2P_VOWELS
from uraikal.g2p import phonemize_word

_VOWEL_CHARS = set("aeiouAEIOU")
_VOWEL_PHONES = set(_G2P_VOWELS)

# Canonical projection: collapses script-only distinctions that ASCII Tanglish does
# not mark (retroflex vs dental N/L/R/T/D, intervocalic fricative x/dh, initial c/s,
# word-final reduced ux) while preserving vowel length, geminates, zh, tr, dr, ng, ny.
_CANON_MAP: dict[str, str] = {
    "ux": "u",
    "N": "n",
    "N:": "n:",
    "L": "l",
    "L:": "l:",
    "R": "r",
    "T": "t",
    "T:": "t:",
    "D": "d",
    "dh": "d",
    "x": "g",
    "c": "s",
}

_PUNCT_TOKENS = {"<space>", ".", ",", "?", "!", ";", ":"}

# Multi-character Tanglish grapheme rules (longest match first)
_TANGLISH_MULTI: list[tuple[str, list[str]]] = [
    # 3-char clusters
    ("ndr", ["n", "dr"]),
    ("ttr", ["tr"]),
    ("tch", ["c:"]),
    ("cch", ["c:"]),
    ("tth", ["t:"]),
    ("ddh", ["t:"]),
    ("ngg", ["ng", "g"]),
    ("njj", ["ny", "j"]),
    # 2-char consonant clusters
    ("zh", ["zh"]),
    ("nj", ["ny", "j"]),
    ("ny", ["ny"]),
    ("gn", ["ny"]),
    ("tr", ["tr"]),
    ("dr", ["dr"]),
    ("th", ["t"]),
    ("dh", ["d"]),
    ("ch", ["c"]),
    ("sh", ["sh"]),
    ("ph", ["f"]),
    ("kh", ["k"]),
    ("gh", ["g"]),
    ("bh", ["b"]),
    # Long vowels & diphthongs
    ("aa", ["a:"]),
    ("ee", ["i:"]),
    ("ii", ["i:"]),
    ("oo", ["u:"]),
    ("uu", ["u:"]),
    ("ae", ["e:"]),
    ("ai", ["ai"]),
    ("au", ["au"]),
    ("ou", ["au"]),
    ("ow", ["au"]),
    # Doubled consonants (geminates)
    ("kk", ["k:"]),
    ("pp", ["p:"]),
    ("tt", ["T:"]),
    ("cc", ["c:"]),
    ("ll", ["l:"]),
    ("LL", ["L:"]),
    ("mm", ["m:"]),
    ("nn", ["n:"]),
    ("NN", ["N:"]),
    ("rr", ["tr"]),
    ("vv", ["v:"]),
    ("yy", ["y:"]),
    ("ss", ["s:"]),
    ("dd", ["T:"]),
]

_TANGLISH_SINGLE: dict[str, list[str]] = {
    # Vowels (uppercase treated as long in HK/ITRANS-style Tanglish)
    "a": ["a"], "A": ["a:"],
    "e": ["e"], "E": ["e:"],
    "i": ["i"], "I": ["i:"],
    "o": ["o"], "O": ["o:"],
    "u": ["u"], "U": ["u:"],
    # Consonants
    "k": ["k"], "q": ["k"], "g": ["g"], "c": ["c"], "s": ["s"], "j": ["j"],
    "T": ["T"], "D": ["D"], "N": ["N"], "L": ["L"], "R": ["R"],
    "t": ["t"], "d": ["d"], "n": ["n"], "p": ["p"], "b": ["b"], "m": ["m"],
    "y": ["y"], "r": ["r"], "l": ["l"], "v": ["v"], "w": ["v"],
    "h": ["h"], "f": ["f"], "z": ["z"], "x": ["k", "s"],
}

_TOKEN_RE = re.compile(
    r"(?P<ta>[\u0B80-\u0BFF]+)|(?P<lat>[A-Za-z]+)|(?P<num>\d+(?:[.,]\d+)*)|(?P<sp>\s+)|(?P<other>.)"
)


def tanglish_word(word: str) -> list[str]:
    """Transduce a single romanized Tanglish word into Tamil phones."""
    w = unicodedata.normalize("NFC", word.strip())
    if not w:
        return []
    # Preserve case only for known retroflex/long markers (T, D, N, L, R, A, E, I, O, U)
    # when the word is mixed-case (not ALL CAPS or Title Case).
    if w.isupper() or (w[0].isupper() and w[1:].islower()):
        w = w.lower()

    out: list[str] = []
    i = 0
    n = len(w)
    while i < n:
        # Context-sensitive 'ng' / 'nk': before a vowel, Tamil ங்க is [ng, g]
        if w[i:i + 2].lower() in ("ng", "nk"):
            nxt = w[i + 2] if i + 2 < n else ""
            if nxt in _VOWEL_CHARS:
                out.extend(["ng", "g"])
            elif nxt.lower() in ("g", "k"):
                out.append("ng")
            else:
                out.append("ng")
            i += 2
            continue

        matched = False
        for pat, ph in _TANGLISH_MULTI:
            if w.startswith(pat, i) or (pat.islower() and w[i:i + len(pat)].lower() == pat):
                out.extend(ph)
                i += len(pat)
                matched = True
                break
        if matched:
            continue

        ch = w[i]
        if ch in _TANGLISH_SINGLE:
            out.extend(_TANGLISH_SINGLE[ch])
        elif ch.lower() in _TANGLISH_SINGLE:
            out.extend(_TANGLISH_SINGLE[ch.lower()])
        i += 1

    # Positional voicing on Tanglish stops to mirror Tamil phonology:
    # intervocalic k -> g, t -> d, p -> b; post-nasal k -> g, t -> d, p -> b.
    nasals = {"ng", "ny", "N", "n", "m"}
    voiced = {"k": "g", "t": "d", "T": "D", "p": "b"}
    for idx, p in enumerate(out):
        if p in voiced:
            prev = out[idx - 1] if idx > 0 else None
            nxt = out[idx + 1] if idx + 1 < len(out) else None
            if prev in nasals:
                out[idx] = voiced[p]
            elif prev in _VOWEL_PHONES and nxt in _VOWEL_PHONES:
                out[idx] = voiced[p]

    return out


def canonicalize_phones(phones: list[str]) -> list[str]:
    """Project raw Tamil/Tanglish phones into the shared canonical phone space."""
    return [_CANON_MAP.get(p, p) for p in phones]


def to_shared_phones(text: str) -> list[str]:
    """Map Tamil script, romanized Tanglish, or mixed text to shared canonical Tamil phones.

    Words are separated by ``<space>``; punctuation is omitted.
    """
    text = unicodedata.normalize("NFC", text).replace("\u200c", "").replace("\u200d", "")
    out: list[str] = []
    need_space = False

    for m in _TOKEN_RE.finditer(text):
        kind, s = m.lastgroup, m.group()
        if kind == "ta":
            ph = canonicalize_phones(phonemize_word(s))
            if ph:
                if need_space and out:
                    out.append("<space>")
                out.extend(ph)
                need_space = False
        elif kind == "lat":
            ph = canonicalize_phones(tanglish_word(s))
            if ph:
                if need_space and out:
                    out.append("<space>")
                out.extend(ph)
                need_space = False
        elif kind == "num":
            ph = canonicalize_phones(phonemize_word(s))
            if ph:
                if need_space and out:
                    out.append("<space>")
                out.extend(ph)
                need_space = False
        elif kind == "sp":
            if out:
                need_space = True
        else:
            if s != "-" and out:
                need_space = True

    return out


def _edit_distance(a: list[str], b: list[str]) -> int:
    """Standard Levenshtein edit distance between two phone sequences."""
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr[j] = min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def cross_script_similarity(tamil: str, tanglish: str) -> float:
    """Return phonetic similarity in [0.0, 1.0] as ``1 - normalized_edit_distance``.

    Compares the shared canonical phone sequences of ``tamil`` and ``tanglish``
    (ignoring word boundary spaces so compound spacing differences do not penalize).
    """
    p1 = [p for p in to_shared_phones(tamil) if p not in _PUNCT_TOKENS]
    p2 = [p for p in to_shared_phones(tanglish) if p not in _PUNCT_TOKENS]
    if not p1 and not p2:
        return 1.0
    denom = max(len(p1), len(p2))
    return 1.0 - (_edit_distance(p1, p2) / denom)
