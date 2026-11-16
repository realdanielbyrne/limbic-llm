"""W19 training-free hippocampal memory (experiments/hippo): controls, read exactness, E1, E2, no parameters.

A tiny random Qwen3 (4 attention layers, GQA 4:2, head 16) with a byte tokenizer; no downloads. The memory
writes at block 1 and reads at block 2 (or 3), on a block window of 8 over 64 real tokens plus the sink.
"""

import sys
from pathlib import Path

import pytest
import torch

transformers = pytest.importorskip("transformers")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import pretrained_loop as pl  # noqa: E402
from hippo.hooks import (HippoLM, content_kv, find_rotary, mem_attention, project_qkv,  # noqa: E402
                         visibility)
from hippo.memory import (HippoConfig, HippoMemory, boundaries, closed_events, context, mismatch,  # noqa: E402
                          plan_slots)

W, T = 8, 65                                                      # 1 sink + 64 real tokens: 8 blocks of W


def tiny_qwen3(dtype=torch.float32, seed=0, attn="sdpa"):
    torch.manual_seed(seed)
    cfg = transformers.Qwen3Config(
        vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
        num_key_value_heads=2, head_dim=16, max_position_embeddings=1024,
        bos_token_id=256, eos_token_id=256, pad_token_id=256)
    model = transformers.AutoModelForCausalLM.from_config(cfg, attn_implementation=attn).to(dtype)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def hcfg(**kw):
    base = dict(tap=1, inject=(2,), slots=2, slot_len=4, min_event=2, max_event=8, taus=(2, 4, 8),
                mismatch_tau=2, tag_tau=8, evict_tau=16.0, chunk=16, code_k=16)
    base.update(kw)
    return HippoConfig(**base)


def tokens(B=2, n=T, seed=0):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, 256, (B, n), generator=g)
    ids[:, 0] = 256                                               # BOS sink
    return ids


def build(cfg=None, dtype=torch.float32, mode="block", window=W):
    return HippoLM(tiny_qwen3(dtype), cfg or hcfg(), window=window, mode=mode, sink=1, pad_id=256)


# ------------------------------------------------------------------ 1, 2
@pytest.mark.parametrize("mode", ["block", "sliding"])
def test_side_off_is_byte_identical_to_the_windowed_base(mode):
    model = tiny_qwen3()
    ids = tokens()
    base = pl.HookedLM(model, None, 1, W, mode, "all", 1, pad_id=256)
    ref = {}
    with torch.no_grad():
        for w in (W, 0):
            with base.condition(w, False):
                ref[w] = base(ids)
    for h in base.handles:
        h.remove()
    lm = HippoLM(model, hcfg(content="native"), window=W, mode=mode, sink=1, pad_id=256)
    with torch.no_grad():
        for w in (W, 0):
            with lm.condition(w, False):
                assert torch.equal(lm(ids), ref[w])
                assert lm.memory.state is None
        lm.close()
        assert torch.equal(model(input_ids=ids.clone(), use_cache=False).logits, ref[0])


@pytest.mark.parametrize("mode", ["block", "sliding"])
@pytest.mark.parametrize("attn", ["sdpa", "eager"])
def test_empty_memory_reproduces_native_windowed_attention(mode, attn):
    lm = HippoLM(tiny_qwen3(attn=attn), hcfg(ctrl="empty", inject=(2, 3)), window=W, mode=mode, sink=1, pad_id=256)
    ids = tokens()
    with torch.no_grad():
        with lm.condition(W, False):
            base = lm(ids)
        with lm.condition(W, True):
            on = lm(ids)
            assert lm.memory.state is not None and int(lm.memory.state.n_valid().max()) == 0
    torch.testing.assert_close(on, base, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------- 3
@pytest.mark.parametrize("mode", ["block", "sliding"])
def test_mem_attention_with_every_out_of_window_key_equals_full_attention(mode):
    model = tiny_qwen3()
    attn = model.model.layers[2].self_attn
    rotary = find_rotary(model)
    g = torch.Generator().manual_seed(3)
    B = 2
    x = torch.randn(B, T, 64, generator=g)
    pe = rotary(x, torch.arange(T)[None])
    full_mask = pl.window_mask(T, T, "sliding", 0, x.device, x.dtype)          # plain causal
    win = visibility(pl.window_mask(T, W, mode, 1, x.device, x.dtype), T, x.device)
    with torch.no_grad():
        ref = attn(hidden_states=x, position_embeddings=pe, attention_mask=full_mask)[0]
        q, k, v = project_qkv(attn, x)
        t = torch.arange(T)[:, None]
        m = torch.arange(T)[None, :]
        idx = m.expand(T, T)[None].expand(B, T, T)
        bias = torch.where((m < t) & ~win[0], 0.0, float("-inf"))[None].expand(B, T, T)
        out = mem_attention(attn, q, k, v, pe, win, k, v, idx, idx, bias, rotary, chunk=7, chunk_elems=1 << 12)
        alone = mem_attention(attn, q, k, v, pe, win, k, v, idx, idx, torch.full_like(bias, float("-inf")),
                              rotary, chunk=7)
        windowed = attn(hidden_states=x, position_embeddings=pe,
                        attention_mask=pl.window_mask(T, W, mode, 1, x.device, x.dtype))[0]
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(alone, windowed, atol=1e-5, rtol=1e-5)
    assert (out - windowed).abs().max() > 1e-3                   # the memory carried something


def test_oracle_native_true_time_gives_full_attention_at_the_read_layer():
    """Through HippoLM: oracle_all + native + true time makes layer L' attend like full attention."""
    lm = build(hcfg(ctrl="oracle_all", content="native"))
    ids = tokens()
    with torch.no_grad():
        with lm.condition(W, True), lm.capture([2]) as cap:
            lm(ids)
        inp = cap[2]
        attn = lm.attn(2)
        got = lm.read(2, attn, inp.x, inp.cos_sin, pl.window_mask(T, W, "block", 1, inp.x.device, inp.x.dtype))
        lm.close()
        ref = attn(hidden_states=inp.x, position_embeddings=inp.cos_sin,
                   attention_mask=pl.window_mask(T, T, "sliding", 0, inp.x.device, inp.x.dtype))[0]
    torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------- 4
def test_resid_content_at_the_next_layer_is_its_native_kv():
    lm = build(hcfg(content="resid", tap=1, inject=(2,)))
    ids = tokens()
    with torch.no_grad(), lm.condition(W, True), lm.capture([2]) as cap:
        lm(ids)
        _, k, v = project_qkv(lm.attn(2), cap[2].x)
        ck, cv = content_kv(lm.blocks[2], lm.memory.state.content)
    torch.testing.assert_close(ck, k[:, 1:].float(), atol=1e-6, rtol=0)
    torch.testing.assert_close(cv, v[:, 1:].float(), atol=1e-6, rtol=0)


# ---------------------------------------------------------------------- 5
ARMS = [
    dict(content="resid"),
    dict(content="mlp"),
    dict(content="mlp", code="softmax"),
    dict(content="native", inject=(2, 3)),
    dict(content="resid", time="ordinal", read_top=1, beta_ctx=1.0, omega=0.05, b_mem=0.5),
    dict(content="resid", time="none", evict="age"),
    dict(content="resid", ctrl="shuffle_time"),
    dict(content="resid", ctrl="random_rel"),
    dict(content="native", ctrl="oracle_all"),
]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("arm", range(len(ARMS)))
def test_e1_later_tokens_leave_earlier_logits_and_state_bitwise_unchanged(arm, dtype):
    """E1 at the LM level, bitwise (bf16: the model and every captured activation are bf16-rounded); the
    memory is live (it changes the output) and, with K = 2, evicts. The state rows ≤ t are also those of a
    run on the prefix alone (the whole-sequence write equals the streaming one)."""
    lm = build(hcfg(**ARMS[arm]), dtype=dtype)
    ids = tokens()
    with torch.no_grad():
        with lm.condition(W, False):
            base = lm(ids)
        with lm.condition(W, True):
            ref = lm(ids)
            st = lm.memory.state
            assert int(st.n_valid().max()) > 0
            assert (ref.float() - base.float()).abs().max() > 0
            if ARMS[arm].get("ctrl") != "oracle_all":
                assert (st.slot_evict[st.slot_avail >= 0] < T - 1).any()          # an eviction happened
            for t0 in (1, 9, 30, 47, 64):
                x = ids.clone()
                x[:, t0:] = torch.randint(0, 256, x[:, t0:].shape, generator=torch.Generator().manual_seed(t0))
                assert torch.equal(lm(x)[:, :t0], ref[:, :t0]), t0
                s2 = lm.memory.state
                assert torch.equal(s2.ids[:, :t0 - 1], st.ids[:, :t0 - 1])
                assert torch.equal(s2.pos[:, :t0 - 1], st.pos[:, :t0 - 1])
            for t0 in (24, 48):
                lm(ids[:, :t0 + 1])
                assert torch.equal(lm.memory.state.ids[:, :t0, :min(st.ids.shape[-1], t0)],
                                   st.ids[:, :t0, :min(st.ids.shape[-1], t0)]), t0


# ---------------------------------------------------------------------- 6
def test_e2_fixed_state():
    cfg = hcfg()
    lm = build(cfg)
    sizes = []
    with torch.no_grad(), lm.condition(W, True):
        for n in (T, 2 * T - 1):
            lm(tokens(n=n))
            st = lm.memory.state
            assert st.ids.shape[-1] == cfg.M == cfg.slots * cfg.slot_len
            assert int(st.n_valid().max()) <= cfg.M and int(st.n_valid().max()) > 0
            sizes.append(lm.memory.state_bytes(W))
    assert sizes[0] == sizes[1] > 0


# ---------------------------------------------------------------------- 7
def test_no_trainable_parameters_and_open_loop_only():
    model = tiny_qwen3()
    n0 = sum(p.numel() for p in model.parameters())
    lm = HippoLM(model, hcfg(content="mlp"), window=W, mode="block", sink=1, pad_id=256)
    assert sum(p.numel() for p in lm.memory.parameters()) == 0 and not list(lm.memory.buffers())
    assert sum(p.numel() for p in model.parameters()) == n0
    assert not any(p.requires_grad for p in model.parameters())
    assert isinstance(lm.memory, HippoMemory)
    for tap, inject in ((2, (2,)), (2, (1,)), (2, (1, 3))):
        with pytest.raises(ValueError):
            HippoConfig(tap=tap, inject=inject)
    with pytest.raises(ValueError):
        HippoLM(tiny_qwen3(), hcfg(tap=1, inject=(4,)), window=W)          # no layer 4
    with pytest.raises(ValueError):
        HippoLM(tiny_qwen3(), hcfg(), window=W, mode="segment")


# ---------------------------------------------------------------------- 8
def test_two_topics_give_one_boundary():
    for seed in range(5):
        g = torch.Generator().manual_seed(seed)
        D = 32
        a, b = torch.randn(D, generator=g), torch.randn(D, generator=g)
        drift = (torch.randn(128, D, generator=g) * 0.05).cumsum(0)    # slow within-topic change
        h = (torch.cat([a.expand(64, D), b.expand(64, D)]) * 3 + drift)[None]
        xt, c = context(h, (4, 64))
        bound = boundaries(mismatch(xt, c[:, :, 0]), kappa=1.0, min_event=8, max_event=1000)
        assert bound[0].nonzero().flatten().tolist() == [64], seed
        assert closed_events(bound[0].tolist()) == [(0, 63)]


def test_eviction_drops_the_lowest_relevance_slot():
    events = [(0, 3), (4, 7), (8, 11)]
    rel = [2.0] * 4 + [0.5] * 4 + [1.0] * 4
    final = list(range(12))
    cfg = hcfg(slots=2, slot_len=4, evict_tau=float("inf"))
    s0, s1, s2 = plan_slots(events, rel, final, cfg)
    assert (s0.avail, s1.avail, s2.avail) == (4, 8, 12)
    assert s1.evict == 12 and s0.evict == -1 and s2.phys == s1.phys
    s0, s1, s2 = plan_slots(events, rel, final, hcfg(slots=2, slot_len=4, evict="age"))
    assert s0.evict == 12 and s1.evict == -1                     # age: the oldest goes
    sel = plan_slots([(0, 7)], [0.1, 3, 0.2, 2, 2, 0.3, 1, 0.4], list(range(8)), hcfg(slot_len=4))[0]
    assert sel.kept == [1, 3, 4, 6] and sel.score == pytest.approx(2.0)   # top-n by r, in position order
