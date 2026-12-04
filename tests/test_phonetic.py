"""Cross-script phonetic bridge tests & benchmark for uraikal.phonetic.

Run: .venv/bin/python tests/test_phonetic.py  or  pytest tests/test_phonetic.py
"""
from uraikal.phonetic import cross_script_similarity, tanglish_word, to_shared_phones

# 36 Tamil <-> Tanglish alignment pairs covering everyday speech, clusters, geminates,
# long vowels, zh/L/N/R, and multi-word phrases.
ALIGNMENT_PAIRS: list[tuple[str, str]] = [
    ("வணக்கம்", "vanakkam"),
    ("தமிழ்", "thamizh"),
    ("தமிழ்", "tamil"),
    ("நான் வரேன்", "naan varen"),
    ("நன்றி", "nandri"),
    ("வெற்றி", "vetri"),
    ("வெற்றி", "vettri"),
    ("தங்கம்", "thangam"),
    ("பஞ்சு", "panju"),
    ("அன்பு", "anbu"),
    ("படம்", "padam"),
    ("பட்டம்", "pattam"),
    ("அது", "adhu"),
    ("அது", "athu"),
    ("மகன்", "magan"),
    ("பசி", "pasi"),
    ("பள்ளி", "palli"),
    ("அம்மா", "ammaa"),
    ("அப்பா", "appaa"),
    ("அக்கா", "akkaa"),
    ("அண்ணா", "annaa"),
    ("தம்பி", "thambi"),
    ("தங்கை", "thangai"),
    ("சென்னை", "chennai"),
    ("மதுரை", "madurai"),
    ("பொங்கல்", "pongal"),
    ("காலை வணக்கம்", "kaalai vanakkam"),
    ("மாலை", "maalai"),
    ("வீடு", "veedu"),
    ("மழை", "mazhai"),
    ("கடல்", "kadal"),
    ("சொல்லு", "sollu"),
    ("வாங்க", "vaanga"),
    ("போங்க", "ponga"),
    ("ரொம்ப நல்லா இருக்கு", "romba nallaa irukku"),
    ("எப்படி இருக்கீங்க", "eppadi irukkeenga"),
    ("கொஞ்சம்", "konjam"),
    ("சாப்பிடு", "saappidu"),
]

# Negative pairs (genuinely different words) should have low similarity.
NEGATIVE_PAIRS: list[tuple[str, str]] = [
    ("வணக்கம்", "nandri"),
    ("தமிழ்", "chennai"),
    ("படம்", "veedu"),
    ("நான் வரேன்", "romba nalla irukku"),
    ("தங்கம்", "mazhai"),
    ("அம்மா", "kadal"),
]


def test_exact_matches():
    for ta, en in [
        ("வணக்கம்", "vanakkam"),
        ("தமிழ்", "thamizh"),
        ("நன்றி", "nandri"),
        ("வெற்றி", "vetri"),
        ("தங்கம்", "thangam"),
        ("படம்", "padam"),
        ("பட்டம்", "pattam"),
        ("சென்னை", "chennai"),
        ("எப்படி இருக்கீங்க", "eppadi irukkeenga"),
    ]:
        assert to_shared_phones(ta) == to_shared_phones(en), (
            ta, en, to_shared_phones(ta), to_shared_phones(en)
        )
        assert cross_script_similarity(ta, en) == 1.0


def test_minimal_pair_distinction():
    # படம் vs பட்டம் must stay distinct (singleton vs geminate)
    assert to_shared_phones("படம்") != to_shared_phones("பட்டம்")
    assert to_shared_phones("padam") != to_shared_phones("pattam")
    assert cross_script_similarity("படம்", "padam") > cross_script_similarity("படம்", "pattam")


def test_tanglish_features():
    assert "zh" in tanglish_word("thamizh")
    assert "zh" in tanglish_word("mazhai")
    assert "ng" in tanglish_word("thangam")
    assert "ny" in tanglish_word("panju")
    assert "a:" in tanglish_word("naan")
    assert "i:" in tanglish_word("veedu")
    assert "u:" in tanglish_word("ooru")
    assert "ai" in tanglish_word("kaalai")
    assert "au" in tanglish_word("mounam")
    assert "k:" in tanglish_word("vanakkam")


def test_cross_script_alignment_benchmark():
    scores = [(ta, en, cross_script_similarity(ta, en)) for ta, en in ALIGNMENT_PAIRS]
    mean_pos = sum(s for _, _, s in scores) / len(scores)
    min_pair = min(scores, key=lambda x: x[2])
    exact_cnt = sum(1 for _, _, s in scores if s == 1.0)
    high_cnt = sum(1 for _, _, s in scores if s >= 0.80)

    neg_scores = [cross_script_similarity(ta, en) for ta, en in NEGATIVE_PAIRS]
    mean_neg = sum(neg_scores) / len(neg_scores)
    max_neg = max(neg_scores)

    assert len(ALIGNMENT_PAIRS) >= 30
    assert mean_pos >= 0.90, f"mean positive similarity too low: {mean_pos:.3f}"
    assert min_pair[2] >= 0.75, f"lowest positive pair too low: {min_pair}"
    assert mean_neg <= 0.35, f"mean negative similarity too high: {mean_neg:.3f}"
    assert max_neg < 0.50, f"max negative similarity too high: {max_neg:.3f}"
    return {
        "n_pairs": len(scores),
        "exact": exact_cnt,
        "high_80": high_cnt,
        "mean_pos": mean_pos,
        "min_pair": min_pair,
        "mean_neg": mean_neg,
        "max_neg": max_neg,
    }


def test_edge_cases():
    assert to_shared_phones("") == []
    assert to_shared_phones("   ") == []
    assert cross_script_similarity("", "") == 1.0
    assert cross_script_similarity("வணக்கம்", "") == 0.0
    # Mixed script sentence
    ph = to_shared_phones("நான் chennai போறேன்")
    assert "<space>" in ph


def _run_all():
    test_exact_matches()
    test_minimal_pair_distinction()
    test_tanglish_features()
    stats = test_cross_script_alignment_benchmark()
    test_edge_cases()
    print(
        f"test_phonetic: {stats['n_pairs']} pairs | exact={stats['exact']}/{stats['n_pairs']} | "
        f">=0.80={stats['high_80']}/{stats['n_pairs']} | mean_pos={stats['mean_pos']:.4f} | "
        f"min={stats['min_pair'][2]:.3f} ({stats['min_pair'][0]}<->{stats['min_pair'][1]}) | "
        f"mean_neg={stats['mean_neg']:.4f}"
    )


if __name__ == "__main__":
    _run_all()
