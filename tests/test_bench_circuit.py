"""CPU tests for experiments/bench/circuit_lm.py (round-13/14 gated memory circuits as round-15 attachments) on a
tiny randomly initialised RecurrentGemma (byte tokenizer, float32 unless stated)."""

import json
import random
import sys
from pathlib import Path

import pytest
import torch

pytest.importorskip("transformers")  # CI installs neither transformers nor the [pretrained] extra

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import pretrained_loop as pl  # noqa: E402
from bench import circuit_lm as C  # noqa: E402

WORDS = ("the cat sat on a mat while dogs ran far away into green hills near old stone walls by the river "
         "under grey skies and children sang").split()
BOS = 256
VARIANTS = ("r13", "r14")


def tiny(window: int, dtype=torch.float32, seed: int = 0):
    from transformers import RecurrentGemmaConfig, RecurrentGemmaForCausalLM
    torch.manual_seed(seed)
    cfg = RecurrentGemmaConfig(vocab_size=300, hidden_size=64, intermediate_size=128, num_hidden_layers=6,
                               num_attention_heads=4, num_key_value_heads=1, head_dim=16, lru_width=64,
                               attention_window_size=window, partial_rotary_factor=0.5, bos_token_id=BOS,
                               eos_token_id=257, pad_token_id=0)
    cfg._attn_implementation = "sdpa"
    return RecurrentGemmaForCausalLM(cfg).eval().to(dtype)


def text_ids(n: int, seed: int = 0) -> torch.Tensor:
    rng = random.Random(seed)
    out = ""
    while len(out) < n + 50:
        out += " ".join(rng.choice(WORDS) for _ in range(rng.randint(3, 7))).capitalize() + ". "
        if rng.random() < 0.15:
            out += "\n"
    return torch.tensor([[BOS] + pl.ByteTokenizer().encode(out)[:n - 1]])


def make(variant: str, **kw) -> C.CircuitAttachment:
    base = dict(early_tap=1, deep_tap=4, budget=48)
    if variant == "r14":
        base["tag_embedder"] = "bow"
    base.update(kw)
    return C.CircuitAttachment(variant, **base)


def run(model, att, ids, **kw):
    att.attach(model, pl.ByteTokenizer())
    try:
        with torch.no_grad():
            return model(input_ids=ids, **kw).logits, att.stats()
    finally:
        att.remove()


# ----------------------------------------------------------------------------------------------- settings
def test_settings_resolved_from_the_records():
    r13, r14 = C.SETTINGS["r13"], C.SETTINGS["r14"]
    assert (r13["early_tap"], r13["deep_tap"], r13["sink"], r13["cap"], r13["budget"]) == (5, 20, 4, 48, 512)
    assert r13["recall"] == "cos_early.max" and r13["store"] == "all"
    assert r13["gate_signal"] == "novelty@64" and abs(r13["slow_threshold"] - 0.8364444827388103) < 1e-15
    assert r14["store"] == "budget" and r14["budget_frac"] == 0.25
    assert (r14["th_key"], r14["th_val"]) == (0.7, 0.9)
    assert (r14["write_tau"], r14["write_agg"]) == (64.0, "max")
    assert (r14["event_tau"], r14["event_mode"], r14["event_th"], r14["tag_tau_s"]) == (64.0, "quant", 0.9, 2.0)
    assert (r14["tag_k"], r14["tag_lam"]) == (4, 0.5)
    with pytest.raises(ValueError):
        C.resolve_settings("r13", nonsense=1)
    with pytest.raises(ValueError):
        C.resolve_settings("r15")
    json.dumps({k: v for k, v in C.SETTINGS.items()})


def test_attachment_protocol_shape():
    att = make("r13")
    assert isinstance(att.name, str) and callable(att.attach) and callable(att.remove) and callable(att.stats)


# ----------------------------------------------------------------------------------------------- parts
def test_stream_spans_match_cut_spans():
    from ca2.selectors13 import TokenTables, cut_spans
    tok = pl.ByteTokenizer()
    flags = C.token_flags(tok, 300)
    tables = TokenTables(tok, 300)
    for seed in range(4):
        ids = text_ids(400, seed)[0].tolist()
        st = C.StreamSpans(flags, 4, 48)
        got = []
        for p, t in enumerate(ids):
            for a, b, c in st.feed(p, t):
                assert c >= b - 1 and c <= b
                got.append((a, b))
        ref = cut_spans(ids, tables, 4, len(ids), 48)
        assert got == ref[:len(got)] and len(ref) - len(got) <= 1     # the stream leaves the last span open


def test_bank_fresh_matches_filterbank_and_step():
    from ca2.circuit import CircuitConfig, FilterBank, novelty
    s = C.resolve_settings("r13", ring=16, slow_threshold=0.9)
    bank = C.Bank(s)
    torch.manual_seed(0)
    h = torch.randn(2, 60, 8) * 3
    h[0, 30] *= 50                                                      # a massive activation
    nov, c, mean, st = bank.fresh(h, [60, 45], [[10, 59], [44]], (16.0,))
    cfg = CircuitConfig(sink=4, ring=16, gate_threshold=0.9)
    fb = FilterBank(cfg)
    for g, L in enumerate((60, 45)):
        fast = fb(h[g:g + 1, :L], None, only_fast=True)
        n64 = novelty(fast.x[0], fast.mean[0], fast.bands[0, :, 2])
        assert torch.allclose(nov[64.0][g, :L], n64, atol=1e-5)
        ref = fb(h[g:g + 1, :L], n64[None])
        pos = [10, 59] if g == 0 else [44]
        assert torch.allclose(c[g], ref.outputs[0, pos, -2], atol=1e-5)
        assert torch.allclose(mean[g], ref.mean[0, pos], atol=1e-5)
    # stepping from a prefix state reproduces the whole-sequence values
    _, _, _, st1 = bank.fresh(h[:1, :40], [40], [[39]], ())
    for t in range(40, 60):
        nv, ct, mt = bank.step(st1, h[0:1, t], torch.ones(1, dtype=torch.bool), ())
        _, cr, mr, _ = bank.fresh(h[:1, :t + 1], [t + 1], [[t]], ())
        assert torch.allclose(ct[0], cr[0][0], atol=1e-5) and torch.allclose(mt[0], mr[0][0], atol=1e-5)
    assert torch.allclose(st1.num[0], st.num[0], atol=1e-4) and int(st1.t[0]) == 60


def test_comparator_batch_matches_circuit():
    from ca2.circuit import comparator
    torch.manual_seed(1)
    d, states, c, m = torch.randn(3, 16), torch.randn(3, 5, 16), torch.randn(3, 16), torch.randn(3, 16) * 0.1
    valid = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 0, 0, 0], [1, 0, 0, 0, 0]], dtype=torch.bool)
    top = torch.tensor([2, 1, 0])
    a = C.comparator_batch(d, states, valid, top, c, m)
    for b in range(3):
        n = int(valid[b].sum())
        ref = comparator(d[b], states[b, :n], int(top[b]), c[b], m[b])["a"]
        assert abs(float(a[b]) - ref) < 1e-5


# ----------------------------------------------------------------------------------------------- identity
@pytest.mark.parametrize("variant", VARIANTS)
def test_attach_remove_is_bitwise_identity(variant):
    m = tiny(64)
    ids = text_ids(300)
    with torch.no_grad():
        base = m(ids).logits
        gb = m.generate(ids[:, :120], max_new_tokens=12, do_sample=False)
    out, st = run(m, make(variant, comparator_threshold=float("-inf")), ids)
    assert st["impl_calls"] == 1 and not torch.equal(out, base)
    with torch.no_grad():
        assert torch.equal(m(ids).logits, base)
        assert torch.equal(m.generate(ids[:, :120], max_new_tokens=12, do_sample=False), gb)
    assert m.config._attn_implementation == "sdpa"


@pytest.mark.parametrize("variant", VARIANTS)
def test_closed_gate_is_the_base_model(variant):
    m = tiny(64)
    ids = text_ids(300)
    with torch.no_grad():
        base = m(ids).logits
    out, st = run(m, make(variant, comparator_threshold=float("inf")), ids)
    assert st["boundaries"] > 0 and st["open_boundaries"] == 0 and st["impl_calls"] == 0
    assert torch.equal(out, base)


# ----------------------------------------------------------------------------------------------- both read paths
def _first_open(att_stats_ids, model, variant, **kw):
    att = make(variant, **kw)
    att.attach(model, pl.ByteTokenizer())
    with torch.no_grad():
        out = model(input_ids=att_stats_ids).logits
    seq = att._seq
    starts = [ep.start for ep in att._plan.epochs[0]]
    st = att.stats()
    att.remove()
    return out, st, (min(starts) if starts else None), seq


@pytest.mark.parametrize("variant", VARIANTS)
def test_inwindow_path_acts_on_short_inputs(variant):
    m = tiny(256)
    ids = text_ids(200)                                                  # shorter than the window
    with torch.no_grad():
        base = m(ids).logits
    out, st, t0, _ = _first_open(ids, m, variant, budget=64, comparator_threshold=float("-inf"))
    assert st["extra_columns"] == 0 and st["inwindow_biased_keys"] > 0 and t0 is not None
    assert torch.allclose(out[0, :t0], base[0, :t0], atol=1e-5)        # before the first read-back: the base model
    assert (out[0, t0:] - base[0, t0:]).abs().max() > 1e-3             # after it: the circuit acts


@pytest.mark.parametrize("variant", VARIANTS)
def test_column_path_acts_beyond_the_window(variant):
    m = tiny(32)
    ids = text_ids(400)
    with torch.no_grad():
        base = m(ids).logits
    out, st, t0, _ = _first_open(ids, m, variant, budget=24, comparator_threshold=float("-inf"),
                                 read_inwindow=False)
    assert st["extra_columns"] > 0 and st["inwindow_biased_keys"] == 0
    assert (out - base).abs().max() > 1e-3


def test_ordinal_distances_stay_in_the_trained_range():
    m = tiny(32)
    ids = text_ids(400)
    att = make("r13", budget=24, comparator_threshold=float("-inf"))
    att.attach(m, pl.ByteTokenizer())
    with torch.no_grad():
        m(input_ids=ids)
    eps = [ep for tab in att._plan.epochs for ep in tab]
    att.remove()
    assert eps
    for ep in eps:
        assert int(ep.pos.numel()) <= 24 and bool((ep.pos[1:] > ep.pos[:-1]).all())
        assert int(ep.delta.min()) >= 32 - 24 and int(ep.delta.max()) < 32
        assert bool((ep.delta[:-1] > ep.delta[1:]).all())               # older → farther


# ----------------------------------------------------------------------------------------------- contract
@pytest.mark.parametrize("variant", VARIANTS)
def test_strict_causality(variant):
    m = tiny(32)
    ids = text_ids(300, seed=3)
    kw = dict(budget=24, comparator_threshold=float("-inf"))
    out, _ = run(m, make(variant, **kw), ids)
    for t in (60, 150, 230):
        pert = ids.clone()
        g = torch.Generator().manual_seed(t)
        pert[0, t + 1:] = torch.randint(1, 255, (ids.shape[1] - t - 1,), generator=g)
        out2, _ = run(m, make(variant, **kw), pert)
        assert torch.allclose(out[0, :t + 1], out2[0, :t + 1], atol=1e-5), t
        assert not torch.allclose(out[0, t + 1:], out2[0, t + 1:], atol=1e-3)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("side", ("left", "right"))
def test_batched_equals_unbatched(variant, side):
    m = tiny(32)
    rows = [text_ids(260, seed=1), text_ids(190, seed=2), text_ids(120, seed=5)]
    kw = dict(budget=24, comparator_threshold=float("-inf"))
    singles = [run(m, make(variant, **kw), r)[0][0] for r in rows]
    L = max(r.shape[1] for r in rows)
    ids = torch.zeros(len(rows), L, dtype=torch.long)
    am = torch.zeros(len(rows), L, dtype=torch.long)
    for i, r in enumerate(rows):
        n = r.shape[1]
        sl = slice(L - n, L) if side == "left" else slice(0, n)
        ids[i, sl], am[i, sl] = r[0], 1
    extra = {"position_ids": (am.cumsum(1) - 1).clamp_min(0)} if side == "left" else {}
    with torch.no_grad():
        base = m(input_ids=ids, attention_mask=am, **extra).logits
    out, st = run(m, make(variant, **kw), ids, attention_mask=am, **extra)
    assert st["impl_calls"] == 1
    for i, r in enumerate(rows):
        n = r.shape[1]
        sl = slice(L - n, L) if side == "left" else slice(0, n)
        with torch.no_grad():
            b1 = m(input_ids=r).logits[0]
        assert torch.allclose(base[i, sl], b1, atol=1e-5)               # the base model is pad-invariant here
        assert torch.allclose(out[i, sl], singles[i], atol=1e-4), i


@pytest.mark.parametrize("variant", VARIANTS)
def test_batched_generate(variant):
    """Unpadded batch: every decode step equals the row's own run. Left-padded batch: it runs, and every unpadded
    row and every prefill equals its own run. (transformers 5.22 builds RecurrentGemma's decode padding mask with
    one key column, because the cache reports length 0 from the recurrent layer 0, so a padded row's decode steps
    attend to nothing even in the plain model; the attachment does not change that.)"""
    m = tiny(32)
    rows = [text_ids(150, seed=1)[0], text_ids(150, seed=2)[0], text_ids(110, seed=3)[0]]
    kw = dict(budget=24, comparator_threshold=float("-inf"))
    att = make(variant, **kw)
    att.attach(m, pl.ByteTokenizer())
    gen = dict(max_new_tokens=20, do_sample=False, output_logits=True, return_dict_in_generate=True)
    try:
        with torch.no_grad():
            singles = [m.generate(input_ids=r[None], **gen) for r in rows]
            g = m.generate(input_ids=torch.stack(rows[:2]), **gen)
            L = 150
            ids = torch.zeros(3, L, dtype=torch.long)
            am = torch.zeros(3, L, dtype=torch.long)
            for i, r in enumerate(rows):
                ids[i, L - len(r):], am[i, L - len(r):] = r, 1
            gp = m.generate(input_ids=ids, attention_mask=am, **gen)
        st = att.stats()
    finally:
        att.remove()
    assert st["sequences"] == 5 and st["calls"] == 5 * 20 and st["open_boundaries"] > 0
    for i in range(2):
        for k in range(20):
            assert torch.allclose(g.logits[k][i], singles[i].logits[k][0], atol=1e-4), (i, k)
            assert torch.allclose(gp.logits[k][i], singles[i].logits[k][0], atol=1e-4), (i, k)
    assert torch.allclose(gp.logits[0][2], singles[2].logits[0][0], atol=1e-4)
    json.dumps(st)


@pytest.mark.parametrize("variant", VARIANTS)
def test_no_leak_across_calls(variant):
    m = tiny(32)
    a, b = text_ids(250, seed=7), text_ids(220, seed=8)
    kw = dict(budget=24, comparator_threshold=float("-inf"))
    att = make(variant, **kw)
    att.attach(m, pl.ByteTokenizer())
    with torch.no_grad():
        m(input_ids=a)
        ob = m(input_ids=b).logits
        g1 = m.generate(b[:, :100], max_new_tokens=15, do_sample=False)
        m.generate(a[:, :150], max_new_tokens=15, do_sample=False)
        g2 = m.generate(b[:, :100], max_new_tokens=15, do_sample=False)
    att.remove()
    fresh, _ = run(m, make(variant, **kw), b)
    assert torch.equal(ob, fresh)
    assert torch.equal(g1, g2)


@pytest.mark.parametrize("variant", VARIANTS)
def test_prefill_then_decode_matches_full_forward(variant):
    """RecurrentGemma's decode path computes the convolution and scan differently from its prefill path; the base
    model's own gap on this config is about 1e-6, so a tolerance of 1e-4 is used for the attached model."""
    m = tiny(32)
    ids = text_ids(140, seed=4)
    kw = dict(budget=24, comparator_threshold=float("-inf"))
    att = make(variant, **kw)
    att.attach(m, pl.ByteTokenizer())
    with torch.no_grad():
        g = m.generate(ids, max_new_tokens=40, do_sample=False, output_logits=True, return_dict_in_generate=True)
    st_gen = att.stats()
    att.remove()
    full, st_full = run(m, make(variant, **kw), g.sequences)
    n = ids.shape[1]
    gap = max(float((g.logits[k][0] - full[0, n - 1 + k]).abs().max()) for k in range(40))
    assert gap < 1e-4
    assert st_gen["open_boundaries"] > 0


# ----------------------------------------------------------------------------------------------- r14 store
def test_r14_store_never_exceeds_its_budget():
    m = tiny(32)
    att = make("r14", budget=24)
    att.attach(m, pl.ByteTokenizer())
    with torch.no_grad():
        m(input_ids=text_ids(900, seed=9))
    seq = att._seq
    st = att.stats()
    att.remove()
    n_spans = seq.rows[0].n_closed
    assert st["budget_max_excess"] == 0 and st["spans_closed"] == n_spans > 20
    assert int(seq.S_valid[0].sum()) <= max(1, round(0.25 * n_spans))
    assert st["write_rejects"] + st["write_replacements"] + st["supersedes"] > 0


def test_r14_write_policy_supersede_and_gate():
    att = make("r14")
    att.flags = C.token_flags(pl.ByteTokenizer(), 300)
    seq = C._Seq(att, 1, 8, "cpu")
    seq.S_tag = torch.zeros(1, seq.S_valid.shape[1], 4)
    seq.tag_num = torch.zeros(1, 4)
    torch.manual_seed(0)
    keys = torch.randn(12, 8)

    def rec(j, key, state, nmax):
        return {"a": 4 + 10 * j, "b": 14 + 10 * j, "key": key, "state": state, "ord": j, "nmax": torch.tensor(nmax),
                "nmean": torch.tensor(0.1), "emb": torch.ones(4)}
    for j in range(8):                                                   # distinct keys: the write gate decides
        att._write(seq, 0, rec(j, keys[j], keys[j] * 0.5 + torch.randn(8), float(j)))
        assert int(seq.S_valid[0].sum()) <= max(1, round(0.25 * (j + 1)))
    kept = sorted(int(seq.S_ord[0, i]) for i in seq.S_valid[0].nonzero()[:, 0])
    assert kept == [6, 7]                                                # the two highest novelty scores
    # a restatement of entry 7 (same key, other value) supersedes it whatever its novelty
    att._write(seq, 0, rec(8, keys[7].clone(), -keys[7] * 3, -1.0))
    kept = sorted(int(seq.S_ord[0, i]) for i in seq.S_valid[0].nonzero()[:, 0])
    assert kept == [6, 8] and att.stats()["supersedes"] == 1


# ----------------------------------------------------------------------------------------------- precision
@pytest.mark.parametrize("variant", VARIANTS)
def test_side_path_is_float32_on_a_bf16_model(variant):
    m = tiny(32, dtype=torch.bfloat16)
    ids = text_ids(250, seed=6)
    att = make(variant, budget=24, comparator_threshold=float("-inf"))
    att.attach(m, pl.ByteTokenizer())
    with torch.no_grad():
        out = m(input_ids=ids).logits
    seq = att._seq
    st = att.stats()
    att.remove()
    assert out.dtype == torch.bfloat16 and torch.isfinite(out.float()).all()
    assert st["open_boundaries"] > 0 and st["extra_columns"] > 0
    for t in (seq.E, seq.S_state, seq.S_key, seq.esum, seq.bank.num, seq.bank.mnum, seq.prev_c):
        assert t.dtype == torch.float32
    assert seq.arch_k[2].dtype == torch.bfloat16                        # the model's own keys, archived as made


def test_mask_with_holes_is_refused():
    m = tiny(32)
    ids = text_ids(60)
    am = torch.ones_like(ids)
    am[0, 20] = 0
    att = make("r13", budget=24)
    att.attach(m, pl.ByteTokenizer())
    try:
        with pytest.raises(ValueError):
            with torch.no_grad():
                m(input_ids=ids, attention_mask=am)
    finally:
        att.remove()
