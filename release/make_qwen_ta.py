"""Builds release/qwen3.5-ta-32k/ from data/tamil_tokenizer/qwen3.5+ta-32k.json, then checks the folder.

qwen3.5+ta-32k is Qwen3.5's tokenizer with 32,000 BPE merges learned on Tamil words, appended after Qwen's own
(experiments/tamil_tokenizer.py, extend()). Phase d (d1-d5) trained Qwen3.5-0.8B-Base with it. The release is that
file byte for byte, next to Qwen3.5-0.8B-Base's own tokenizer_config.json (special tokens, chat template) with
its class set to PreTrainedTokenizerFast. Checks:
- AutoTokenizer loads the folder with trust_remote_code=False;
- ids 0-248,076 are stock Qwen3.5-0.8B-Base's tokens and special tokens, as transformers loads it, and the chat
  template gives the same text;
- every new token but one (Delhi, id 273,964) holds Tamil bytes, so text without Tamil gets stock Qwen's ids, unless
  it has Delhi with no space before it;
- on every held-out slice in data/bpb-c/eval.json (private: it stays on our machines) it gives exactly the source
  file's ids, and every passage decodes back to its NFC form. English and romanized Tamil get stock Qwen's ids.

    .venv/bin/python release/make_qwen_ta.py
    .venv/bin/python release/make_qwen_ta.py --clean-v2 --out release/qwen3.5-ta-32k-v2

Writes results/experiments/qwen3.5_ta_32k_check.json.
"""
import argparse
import copy
import hashlib
import json
import shutil
import unicodedata
from pathlib import Path

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer
from transformers import AutoTokenizer

from uraikal.tokenizer_eval import measure

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/tamil_tokenizer/qwen3.5+ta-32k.json"
OUT = ROOT / "release/qwen3.5-ta-32k"
BASE = "Qwen/Qwen3.5-0.8B-Base"
SHOWN = [*range(33, 127), *range(161, 173), *range(174, 256)]  # bytes that byte-level BPE writes as themselves
BYTE = {chr(b): b for b in SHOWN} | {chr(256 + i): b for i, b in enumerate(b for b in range(256) if b not in SHOWN)}


def token_bytes(token):
    return bytes(BYTE[c] for c in token)


def is_junk_token(raw_bytes: bytes) -> str | None:
    """Return a rejection reason if an extended token is invalid UTF-8, crawl/Latin junk, or lacks Tamil bytes."""
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return "invalid_utf8"
    if "\n" in text or "\r" in text or "\\" in text or any("A" <= c <= "Z" or "a" <= c <= "z" for c in text):
        return "junk_crawl"
    # In valid UTF-8, E0 AE and E0 AF only ever start a character in U+0B80-U+0BFF, the Tamil block.
    if b"\xe0\xae" not in raw_bytes and b"\xe0\xaf" not in raw_bytes:
        return "no_tamil"
    return None


def validate_new_tokens(tokens):
    """Classify any problematic newly-added byte-level BPE tokens."""
    issues = {"invalid_utf8": [], "junk_crawl": [], "no_tamil": []}
    for tok in tokens:
        raw = token_bytes(tok)
        reason = is_junk_token(raw)
        if reason is not None:
            issues[reason].append(tok if reason == "invalid_utf8" else raw.decode("utf-8"))
    return issues


def clean_v2_spec(spec: dict, base_vocab_size: int, base_merges: int):
    """Strip invalid UTF-8, \\n/Latin crawl-garbage, and non-Tamil extended tokens plus any dependent merges.

    Preserves base ids 0..base_vocab_size-1 and base merges 0..base_merges-1 unchanged, compacts surviving
    extended token ids sequentially from base_vocab_size, and validates zero junk / invalid UTF-8 tokens.
    """
    cleaned = copy.deepcopy(spec)
    old_vocab = cleaned["model"]["vocab"]
    old_merges = cleaned["model"]["merges"]
    base_vocab = {t: i for t, i in old_vocab.items() if i < base_vocab_size}
    kept_merges = list(old_merges[:base_merges])
    dropped = set()
    counts = {"invalid_utf8": 0, "junk_crawl": 0, "no_tamil": 0, "cascade": 0}
    next_id = base_vocab_size
    surviving_new = []

    for m in old_merges[base_merges:]:
        a, b = m.split(" ", 1) if isinstance(m, str) else m
        ab = a + b
        reason = is_junk_token(token_bytes(ab))
        if reason is not None:
            dropped.add(ab)
            counts[reason] += 1
            continue
        if a in dropped or b in dropped:
            dropped.add(ab)
            counts["cascade"] += 1
            continue
        kept_merges.append(m)
        if ab not in base_vocab:
            base_vocab[ab] = next_id
            next_id += 1
            surviving_new.append(ab)

    issues = validate_new_tokens(surviving_new)
    assert not any(issues.values()), f"cleaned v2 spec still has invalid/junk tokens: {issues}"
    cleaned["model"]["vocab"] = base_vocab
    cleaned["model"]["merges"] = kept_merges
    stats = {"dropped": len(dropped), "kept_new_tokens": len(surviving_new), "reasons": counts}
    return cleaned, stats


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build and check release/qwen3.5-ta-32k (v1 or cleaned v2).")
    parser.add_argument("--src", type=Path, default=SRC, help="source extended tokenizer.json")
    parser.add_argument("--out", type=Path, default=OUT, help="output directory")
    parser.add_argument("--clean-v2", action="store_true",
                        help="strip \\n/Latin crawl-garbage & invalid UTF-8 tokens and validate zero junk before writing")
    args = parser.parse_args(argv)

    config = Path(hf_hub_download(BASE, "tokenizer_config.json"))
    stock = AutoTokenizer.from_pretrained(BASE)
    k = len(stock)
    args.out.mkdir(parents=True, exist_ok=True)
    clean_stats = None
    if args.clean_v2:
        stock_spec = json.loads(stock.backend_tokenizer.to_str())
        src_spec = json.loads(args.src.read_text(encoding="utf-8"))
        cleaned_spec, clean_stats = clean_v2_spec(src_spec, k, len(stock_spec["model"]["merges"]))
        # Validate by round-tripping through tokenizers before writing to disk
        source = Tokenizer.from_str(json.dumps(cleaned_spec, ensure_ascii=False))
        (args.out / "tokenizer.json").write_text(json.dumps(cleaned_spec, ensure_ascii=False), encoding="utf-8")
    else:
        shutil.copyfile(args.src, args.out / "tokenizer.json")
        source = Tokenizer.from_file(str(args.src))
    settings = json.load(open(config, encoding="utf-8"))
    # Qwen2Tokenizer rebuilds the BPE in transformers 5, and the rebuilt one makes more tokens than stock Qwen on
    # Tamil (0.224 against 0.173 per byte on D4.web); the plain fast class reads tokenizer.json as it is.
    settings["tokenizer_class"] = "PreTrainedTokenizerFast"
    json.dump(settings, open(args.out / "tokenizer_config.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    loaded = AutoTokenizer.from_pretrained(args.out, trust_remote_code=False)
    if args.clean_v2:
        assert k == 248_077 and len(loaded) == k + clean_stats["kept_new_tokens"], (k, len(loaded), clean_stats)
    else:
        assert (k, len(loaded)) == (248_077, 280_077), (k, len(loaded))
    assert loaded.convert_ids_to_tokens(list(range(k))) == stock.convert_ids_to_tokens(list(range(k)))
    assert loaded.special_tokens_map == stock.special_tokens_map and loaded.eos_token_id == stock.eos_token_id
    assert {i: (t.content, t.special) for i, t in loaded.added_tokens_decoder.items()} == \
           {i: (t.content, t.special) for i, t in stock.added_tokens_decoder.items()}
    chat = [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi"}]
    assert loaded.apply_chat_template(chat, tokenize=False) == stock.apply_chat_template(chat, tokenize=False)
    new_toks = loaded.convert_ids_to_tokens(list(range(k, len(loaded))))
    issues = validate_new_tokens(new_toks)
    if args.clean_v2:
        assert not any(issues.values()), f"v2 validation failed: {issues}"
        no_tamil = []
    else:
        new = [token_bytes(t) for t in new_toks]
        no_tamil = [b.decode() for b in new if b"\xe0\xae" not in b and b"\xe0\xaf" not in b]
        assert no_tamil == ["Delhi"], no_tamil  # from words like Delhiயில்; it only fires with no space before it

    report = {"source": str(args.src.relative_to(ROOT)) if args.src.is_relative_to(ROOT) else str(args.src),
              "clean_v2": args.clean_v2,
              "clean_stats": clean_stats,
              "tokenizer_json_sha256": hashlib.sha256((args.out / "tokenizer.json").read_bytes()).hexdigest(),
              "tokenizer_config_from": f"{BASE}@{config.parent.name}",
              "base_tokens": k, "vocab_size": len(loaded), "new_tokens_without_tamil": no_tamil,
              "token_issues": {key: len(val) for key, val in issues.items()},
              "slices": {}, "d4": {}}
    held = json.load(open(ROOT / "data/bpb-c/eval.json", encoding="utf-8"))
    for name, texts in held.items():
        same = exact = as_stock = n_ids = n_stock = n_bytes = 0
        for text in texts:
            ids = loaded(text, add_special_tokens=False)["input_ids"]
            old = stock(text, add_special_tokens=False)["input_ids"]
            same += ids == source.encode(text).ids
            exact += loaded.decode(ids) == unicodedata.normalize("NFC", text)
            as_stock += ids == old
            n_ids, n_stock, n_bytes = n_ids + len(ids), n_stock + len(old), n_bytes + len(text.encode())
        row = {"passages": len(texts), "same_ids": same, "exact_round_trip": exact, "same_ids_as_stock": as_stock,
               "tokens_per_byte": round(n_ids / n_bytes, 4), "stock_tokens_per_byte": round(n_stock / n_bytes, 4)}
        report["slices"][name] = row
        print(name, row, flush=True)
        assert same == exact == len(texts), name
        assert name not in ("english", "romanized") or as_stock == len(texts), name
    for name in ("fresh.web", "D4.web", "D4.literature"):
        report["d4"][name] = {"extended": measure(loaded, held[name]), "stock": measure(stock, held[name])}
        print(name, {w: {m: round(v[m], 4) for m in ("tokens_per_word", "letter_cut_words")}
                     for w, v in report["d4"][name].items()}, flush=True)
    sample = "தமிழ் எழுத்து: க் கா கி கீ கு கூ கெ கே கை கொ கோ கௌ, ஸ்ரீ, க்ஷ. Tamil and English, 2026."
    assert loaded.decode(loaded(sample)["input_ids"]) == sample
    report["sample_tokens"] = {"extended": loaded.tokenize("தமிழ் எழுத்து"), "stock": stock.tokenize("தமிழ் எழுத்து")}
    check_name = "qwen3.5_ta_32k_v2_check.json" if args.clean_v2 else "qwen3.5_ta_32k_check.json"
    json.dump(report, open(ROOT / "results/experiments" / check_name, "w"), indent=1, ensure_ascii=False)
    print(report["tokenizer_json_sha256"], report["sample_tokens"])


if __name__ == "__main__":
    main()
