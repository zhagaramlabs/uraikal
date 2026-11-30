"""Regression tests for Wave 2 ML-integrity and tokenizer-v2 fixes.

Run: .venv/bin/python experiments/test_bpb_fixes.py
"""
import argparse
import gzip
import json
import math
import random
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "release"))

import make_ezhuthu
import make_qwen_ta
import tamil_tokenizer_morph as morph
import tamil_tokenizer_r2 as r2
import tokenizer_bpb as tb

if not torch.cuda.is_available():
    from transformers import LlamaForCausalLM  # noqa: F401
    torch.backends.mps.is_available = lambda: False


def test_aligned_vocab_and_logit_slicing():
    """(a) 128-aligned vocab + logit slicing masks padding rows completely (zero prob mass, zero grad)."""
    torch.manual_seed(0)
    active_vocab = 70
    model, ctx = tb.model_for(64, "tiny")
    model.resize_token_embeddings(active_vocab, pad_to_multiple_of=128, mean_resizing=False)
    emb = model.get_input_embeddings().weight
    assert emb.shape[0] == 128 and emb.shape[0] % 128 == 0
    assert model.get_output_embeddings().weight.data_ptr() == emb.data_ptr()

    # Build a minimal BPE tokenizer with vocab <= 69 so bos=69 fits in active_vocab=70
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.train_from_iterator(["a b c d e f g h"] * 10, trainers.BpeTrainer(vocab_size=50))
    bos = active_vocab - 1

    # Compare loss, grad, bits_per_byte, and accuracy with padding rows = 0 vs huge garbage (100.0)
    x = torch.tensor([[bos, 1, 2, 3, 4, 5]], dtype=torch.long)
    with torch.no_grad():
        emb[active_vocab:].zero_()
    logits_zero = model(x[:, :-1]).logits[..., :active_vocab]
    loss_zero = torch.nn.functional.cross_entropy(logits_zero.flatten(0, 1).float(), x[:, 1:].flatten())
    bpb_zero = tb.bits_per_byte(model, tok, bos, ["a b c d e"], ctx, torch.device("cpu"), active_vocab=active_vocab)
    items = [{"context": "a b", "choices": [" c d", " e f"], "label": 0}]
    acc_zero = tb.accuracy(model, tok, bos, items, ctx, torch.device("cpu"), active_vocab=active_vocab)

    with torch.no_grad():
        emb[active_vocab:].fill_(100.0)
    model.zero_grad(set_to_none=True)
    logits_junk = model(x[:, :-1]).logits[..., :active_vocab]
    loss_junk = torch.nn.functional.cross_entropy(logits_junk.flatten(0, 1).float(), x[:, 1:].flatten())
    loss_junk.backward()
    bpb_junk = tb.bits_per_byte(model, tok, bos, ["a b c d e"], ctx, torch.device("cpu"), active_vocab=active_vocab)
    acc_junk = tb.accuracy(model, tok, bos, items, ctx, torch.device("cpu"), active_vocab=active_vocab)

    assert torch.allclose(loss_zero, loss_junk, atol=1e-6), (loss_zero.item(), loss_junk.item())
    assert torch.all(emb.grad[active_vocab:] == 0), f"padding rows got non-zero grad: {emb.grad[active_vocab:].abs().max()}"
    assert abs(bpb_zero - bpb_junk) < 1e-6, (bpb_zero, bpb_junk)
    assert acc_zero == acc_junk

    # Also verify accuracy() guards empty choices and choices longer than ctx
    edge_items = [
        {"context": "a b", "choices": ["", " c d"], "label": 1},
        {"context": "a b", "choices": [" c d e f g h a b c d e f", " c"], "label": 0},
    ]
    acc_edge = tb.accuracy(model, tok, bos, edge_items, ctx=4, device=torch.device("cpu"), active_vocab=active_vocab)
    assert 0.0 <= acc_edge <= 1.0
    assert tb.accuracy(model, tok, bos, [], ctx=4, device=torch.device("cpu"), active_vocab=active_vocab) == 0.0


def test_param_groups_and_new_lr_no_tail_decay():
    """(b) Proper no_decay param groups + --new-lr 10 does NOT decay unseen tail rows."""
    class MockHybridModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = nn.Embedding(128, 16)
            self.linear_proj = nn.Linear(16, 16, bias=True)
            self.input_layernorm = nn.LayerNorm(16)
            self.conv1d = nn.Conv1d(16, 16, kernel_size=4, groups=16)
            self.A_log = nn.Parameter(torch.zeros(16))
            self.dt_bias = nn.Parameter(torch.zeros(16))
            self.lm_head = nn.Linear(16, 128, bias=False)
            self.lm_head.weight = self.embed_tokens.weight  # tied

        def get_input_embeddings(self):
            return self.embed_tokens

        def get_output_embeddings(self):
            return self.lm_head

    torch.manual_seed(0)
    m = MockHybridModel()
    groups = tb.param_groups(m, weight_decay=0.1)
    decay_ids = {id(p) for p in groups[0]["params"]}
    no_decay_ids = {id(p) for p in groups[1]["params"]}
    assert groups[0]["weight_decay"] == 0.1 and groups[1]["weight_decay"] == 0.0
    assert id(m.linear_proj.weight) in decay_ids
    for p in (m.embed_tokens.weight, m.linear_proj.bias, m.input_layernorm.weight, m.input_layernorm.bias,
              m.conv1d.weight, m.conv1d.bias, m.A_log, m.dt_bias):
        assert id(p) in no_decay_ids, f"expected {p.shape} in no_decay"
        assert id(p) not in decay_ids

    # Simulate 5 steps of --new-lr 10 where rows [added:added+5] get gradients and tail [added+5:active] are unseen
    added, active, new_lr = 64, 100, 10.0
    emb = m.embed_tokens.weight
    with torch.no_grad():
        emb[active:].zero_()
    tail_init = emb[added + 5:active].detach().clone()
    pad_init = emb[active:].detach().clone()
    seen_init = emb[added:added + 5].detach().clone()

    opt = torch.optim.AdamW(groups, lr=1e-2, betas=(0.9, 0.95))
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        # Only rows [0:2] and [added:added+5] appear as inputs; logits are sliced to [:active]
        idx = torch.tensor([0, 1, added, added + 1, added + 2, added + 3, added + 4])
        h = m.linear_proj(m.embed_tokens(idx))
        logits = (h @ emb.T)[..., :active]
        # Loss over only [0:added+5] so tail rows [added+5:active] have exact grad == 0
        loss = logits[..., :added + 5].pow(2).mean()
        loss.backward()
        assert torch.all(emb.grad[added + 5:] == 0)
        before = emb[added:active].detach().clone()
        opt.step()
        with torch.no_grad():
            emb[added:active] = before + new_lr * (emb[added:active] - before)

    # Unseen tail rows (grad == 0) and padding rows must be BIT-FOR-BIT unchanged (no 10x weight decay!)
    assert torch.equal(emb[added + 5:active], tail_init), (
        f"unseen tail rows decayed! max diff={(emb[added + 5:active] - tail_init).abs().max().item()}"
    )
    assert torch.equal(emb[active:], pad_init), "padding rows changed!"
    # Seen added rows must actually have moved significantly
    assert (emb[added:added + 5] - seen_init).abs().max().item() > 0.05


def test_cosine_lr_schedule():
    """(c) Cosine LR hits exact 1.0 at warm - 1 even for short 50-step ablations (steps=50, warm=25)."""
    assert tb.lr_factor(24, 50, 25) == 1.0
    assert tb.lr_factor(25, 50, 25) == 1.0
    assert abs(tb.lr_factor(0, 50, 25) - 1 / 25) < 1e-12
    assert abs(tb.lr_factor(50, 50, 25) - 0.1) < 1e-12
    # Monotone warmup then monotone cosine decay
    warm_vals = [tb.lr_factor(s, 50, 25) for s in range(25)]
    decay_vals = [tb.lr_factor(s, 50, 25) for s in range(25, 51)]
    assert all(warm_vals[i] < warm_vals[i + 1] for i in range(len(warm_vals) - 1))
    assert all(decay_vals[i] > decay_vals[i + 1] for i in range(len(decay_vals) - 1))
    # Also check warm == 1 and steps == warm edge cases
    assert tb.lr_factor(0, 10, 1) == 1.0
    assert tb.lr_factor(0, 1, 1) == 1.0


def test_microbatch_averaged_step_loss_and_setup_isolation():
    """(d) Logged step_loss equals weighted mean across ALL microbatches, not just the last microbatch."""
    words = "அம்மா அப்பா வீடு பள்ளி மழை நிலா கடல் மரம் பூ நதி".split()
    rng = random.Random(7)
    docs = [" ".join(rng.choices(words, k=60)) for _ in range(80)]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        tb.BPB, tb.RESULTS = tmp / "bpb", tmp / "results"
        tb.BPB.mkdir()
        with gzip.open(tb.BPB / "train.jsonl.gz", "wt", encoding="utf-8") as f:
            f.writelines(json.dumps({"text": d}, ensure_ascii=False) + "\n" for d in docs)
        json.dump({"held": docs[:2]}, open(tb.BPB / "eval.json", "w"), ensure_ascii=False)
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.Whitespace()
        tok.train_from_iterator(docs, trainers.BpeTrainer(vocab_size=80))
        tok_path = tmp / "tok1.json"
        tok.save(str(tok_path))

        # Compute exact expected step-0 loss over 4 microbatches of size 1
        backend, n = tb.tokenizer(str(tok_path))
        bos = n
        active_vocab = n + 1
        stream = tb.tokens(backend, bos, "avgcheck")
        torch.manual_seed(0)
        ref_model, ctx = tb.model_for(-(-active_vocab // 128) * 128, "tiny")
        seqs = (len(stream) - 1) // ctx
        order = np.random.default_rng(0).permutation(seqs)[:4]
        mb_losses = []
        with torch.no_grad():
            for k in order:
                x = torch.from_numpy(stream[k * ctx: k * ctx + ctx + 1].astype(np.int64))[None]
                logits = ref_model(x[:, :-1]).logits[..., :active_vocab]
                mb_losses.append(torch.nn.functional.cross_entropy(logits.flatten(0, 1).float(), x[:, 1:].flatten()).item())
        expected_mean = sum(mb_losses) / len(mb_losses)

        # Run 1 training step with batch=4, micro=1
        tb.train(argparse.Namespace(
            tokenizer=str(tok_path), name="avgcheck", seed=0, size="tiny", batch=4, micro=1, lr=1e-3, log_every=1,
            no_compile=True, max_steps=1, steps=1, save_minutes=30, stop_at=None, base=None))
        res = json.load(open(tb.RESULTS / "avgcheck.json"))
        logged = res["log"][0]["loss"]
        assert logged == round(expected_mean, 4), (logged, round(expected_mean, 4), mb_losses)
        # Ensure our test case actually has distinct microbatch losses so mean != last
        assert abs(mb_losses[-1] - expected_mean) > 1e-4, mb_losses

        # Verify checkpoint setup isolation: a second tokenizer file with same vocab cannot cross-resume
        tok2_path = tmp / "tok2.json"
        tok.save(str(tok2_path))
        tb.train(argparse.Namespace(
            tokenizer=str(tok_path), name="iso", seed=0, size="tiny", batch=4, micro=2, lr=1e-3, log_every=1,
            no_compile=True, max_steps=2, steps=2, save_minutes=30, stop_at=1, base=None))
        assert (tb.RESULTS / "iso.ckpt").exists()
        try:
            tb.train(argparse.Namespace(
                tokenizer=str(tok2_path), name="iso", seed=0, size="tiny", batch=4, micro=2, lr=1e-3, log_every=1,
                no_compile=True, max_steps=2, steps=2, save_minutes=30, stop_at=None, base=None))
            raise AssertionError("expected setup mismatch error when resuming with a different tokenizer path")
        except AssertionError as exc:
            assert "another setup" in str(exc), str(exc)


def test_fresh_shingle_drops_all_shared_candidates():
    """(e) filter_fresh drops EVERY candidate sharing an 8-gram with training text (no dict overwrite bug)."""
    shared = "ஒன்று இரண்டு மூன்று நான்கு ஐந்து ஆறு ஏழு எட்டு"
    c0 = f"முதல் வாக்கியம் {shared} முடிவு ஒன்று"
    c1 = f"இரண்டாம் வாக்கியம் {shared} முடிவு இரண்டு"
    c2 = "முற்றிலும் வேறுபட்ட சுத்தமான தமிழ் வாக்கியம் இது எங்கும் இல்லை"
    train = [f"பயிற்சி உரை {shared} கூடுதல் சொற்கள்"]
    kept, seen = tb.filter_fresh([c0, c1, c2], train, n=10, gram=8)
    assert seen == {0, 1}, f"both c0 and c1 must be flagged as contaminated, got seen={seen}"
    assert kept == [c2], f"expected only clean c2, got {kept}"


def test_tokenizer_v2_helpers():
    """(f) Verify Ezhuthu pad_token + pinned-299 + stem-grouped Morph-F1 + Qwen --clean-v2 filter."""
    # 1. Ezhuthu 299 core letters and pad_token working out of the box
    assert len(make_ezhuthu.CORE_TAMIL_LETTERS) == 299
    assert len(r2.CORE_TAMIL_LETTERS) == 299
    ez = AutoTokenizer.from_pretrained(ROOT / "release/ezhuthu-64k", trust_remote_code=False)
    assert ez.pad_token == "<|endoftext|>" and ez.pad_token_id == 64_000
    padded = ez(["தமிழ்", "தமிழ் எழுத்து"], padding=True)
    assert len(padded["input_ids"][0]) == len(padded["input_ids"][1])
    assert make_ezhuthu.missing_core_letters(ez.get_vocab()) == ["ஙெ", "ஙௌ", "ஞௌ", "ழௌ"]

    # 2. grapheme_bpe pins all 299 Tamil+Grantha letters & blocks mixed Latin+Tamil junk
    pattern = r"[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    tok_v2 = r2.grapheme_bpe(["காவலனால் வந்தது aௗ Vா " * 50], 1000, pattern, morph.cutter({"காவலனால்": 3}))
    v = tok_v2.get_vocab()
    assert make_ezhuthu.missing_core_letters(v) == []
    assert "aௗ" not in v and "Vா" not in v
    assert " காவலனால்" not in v and " காவல" in v and "னால்" in v

    # 3. Morph-F1 split_tamilmorph_rows hashes by stem, so zero stems overlap between train & held
    rows = []
    for i in range(40):
        stem = f"காவல{chr(0x0B95 + (i % 10))}"
        for suf in ("னால்", "னின்", "னுக்கு", "னை"):
            rows.append({"wordform": stem + suf, "stem": stem})
    train_tbl, held_tbl = morph.split_tamilmorph_rows(rows)
    assert train_tbl and held_tbl
    train_stems = {r["stem"] for r in rows if r["wordform"] in train_tbl}
    held_stems = {r["stem"] for r in rows if r["wordform"] in held_tbl}
    assert train_stems.isdisjoint(held_stems), f"stem leakage detected: {train_stems & held_stems}"

    # 4. Qwen clean_v2_spec strips all invalid UTF-8 and \n/Latin junk from v1 spec (read-only)
    q_spec = json.loads((ROOT / "release/qwen3.5-ta-32k/tokenizer.json").read_text(encoding="utf-8"))
    cleaned, stats = make_qwen_ta.clean_v2_spec(q_spec, base_vocab_size=248_077, base_merges=247_587)
    assert stats["reasons"]["invalid_utf8"] == 2
    assert stats["reasons"]["junk_crawl"] == 41
    assert stats["reasons"]["cascade"] == 4
    assert stats["dropped"] == 47 and stats["kept_new_tokens"] == 31_953
    new_toks = [t for t, i in cleaned["model"]["vocab"].items() if i >= 248_077]
    issues = make_qwen_ta.validate_new_tokens(new_toks)
    assert not any(issues.values()), issues
    rt = Tokenizer.from_str(json.dumps(cleaned, ensure_ascii=False))
    sample = "தமிழ் எழுத்து: க் கா கி கீ. Hello Delhi 2026."
    assert rt.decode(rt.encode(sample).ids) == sample

    # 5. Version bump check
    import uraikal
    assert uraikal.__version__ == "0.2.0", uraikal.__version__


if __name__ == "__main__":
    test_aligned_vocab_and_logit_slicing()
    test_param_groups_and_new_lr_no_tail_decay()
    test_cosine_lr_schedule()
    test_microbatch_averaged_step_loss_and_setup_isolation()
    test_fresh_shingle_drops_all_shared_candidates()
    test_tokenizer_v2_helpers()
    print("all Wave 2 regression tests passed")
