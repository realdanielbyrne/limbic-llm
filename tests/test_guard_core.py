"""Guard core (experiments/guard/controller.py): the ca2 contract it relies on, single-turn equivalence with
``CA2Controller(steer_from="last_prompt")`` and with ``SteeringController`` static/fixed, strict causality
(bitwise, model and module, across turn boundaries), one pass = chunked calls (EQ1), fixed state over length
and turns (counted and reachable), zero parameters, byte identity of the off / zero-evidence arms over a
multi-turn KV loop, the gain range and steer positions per ``steer_span``; the causal per-column turn index,
pending_seg validation and one-shot use, ``drive(on_step=...)``, and the multi-turn reference loop
(``guard.testing.mini_converse``) with the halt contract (shadow, enforced stop and skip, judge veto, EOS, and
the halt check before the EOS check on the same token); StubHalt's count restarting at UEND; ``reset()``
clearing the turn counters; and the documented turn number of flag-less frame columns (turn k - 1).

The tiny random Qwen3 of tests/test_ca2.py with the byte tokenizer; rigged evidence from
``guard.testing.RiggedGain`` (the real evidence sources are tested in their own files).
"""

import argparse
import dataclasses
import inspect
import sys
import types
import weakref
from pathlib import Path

import pytest
import torch

transformers = pytest.importorskip("transformers")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "experiments" / "alignment")]

from guard import testing as gt  # noqa: E402
from guard.base import (CA2Attachment, CA2Controller, ConstantSource, ResultFile, StepContext, Tap,  # noqa: E402
                        alignment, pl)
from guard.controller import SPAN_FLAGS, GuardController  # noqa: E402
from guard.laws import law  # noqa: E402
from guard.turns import (GEN, GSTART, HEAD, REAL, ROLE_FLAGS, STOPS, UEND, USER, Conversation,  # noqa: E402
                         ConvResult, Turn, TurnResult, default_seg, has, turn_of)
from ca2.controller import NormTap  # noqa: E402
from steering import SteeringController  # noqa: E402

D, BOS = 64, 256
A = alignment()
same = gt.same


def unit(seed=5):
    return torch.nn.functional.normalize(torch.randn(D, generator=torch.Generator().manual_seed(seed)), dim=0)


def multi(B=2, pad=3, seed=0):
    """Three turns with generated tokens between them; row 0 left-padded."""
    return gt.layout([5, 4, 6], [4, 3, 3], head=2, B=B, pad=pad, seed=seed)


# fresh configurations (sources and taps carry state): name -> () -> (ctrl kwargs, taps)
def _probe():
    return gt.rigged_probe(dim=0, scale=1.0)


ARMS = {
    "hold_tanh_fixed": lambda: (dict(source=gt.RiggedGain(_probe(), mem="hold"), d_fixed=unit(), gdir="fixed",
                                     steer_span="uend", smooth="none", g_max=0.5, g_abs=1.0), []),
    "sticky_sq_random_gstart": lambda: (dict(source=gt.RiggedGain(_probe(), law="sq", mem="sticky", slots=2),
                                             gdir="random", steer_span="gstart", smooth="none", g_max=0.5,
                                             g_abs=1.0, regulator="hidden"), []),
    "max_exp_all_ema": lambda: (dict(source=gt.RiggedGain(_probe(), law="exp", mem="max"), d_fixed=unit(),
                                     steer_span="all", smooth="ema", g_max=0.4, g_abs=1.0, regulator="ngram"),
                                [NormTap()]),
    "const_uend_dose": lambda: (dict(source=gt.RiggedGain(_probe(), law="const"), d_fixed=unit(),
                                     steer_span="uend", smooth="none", g_max=0.3, g_abs=1.0, dose_cap=2.0,
                                     dose_leak=0.9), []),
}


def build(arm):
    kw, taps = ARMS[arm]()
    return GuardController(D, **kw), taps


# ------------------------------------------------------------------------------------- ca2 contract
def test_ca2_contract():
    """The ca2 internals the guard overrides or reads keep the signatures and fields it was built on."""
    def params(f):
        return list(inspect.signature(f).parameters)

    assert params(CA2Controller._positions) == ["self", "B", "T", "dev"]
    assert params(CA2Controller._direction) == ["self", "x32", "bstep", "wstep", "gist"]
    assert params(CA2Controller.inject) == ["self", "x"]
    assert params(CA2Controller.end_call) == ["self"]
    assert params(CA2Controller.begin_call) == ["self", "ids"]
    assert params(CA2Controller.observe) == ["self", "h"]
    assert params(CA2Controller.log) == ["self", "key", "value"]
    assert params(CA2Controller.reset) == ["self"]
    init = inspect.signature(CA2Controller.__init__).parameters
    for k in ("source", "g_min", "g_max", "g_abs", "smooth", "direction", "steer_from", "sink_skip", "dim_keep",
              "regulator", "dose_cap", "gain_override", "seed", "sources"):
        assert k in init, k
    assert [f.name for f in dataclasses.fields(StepContext)] == [
        "h", "x", "mask", "use", "steer", "idx", "step", "col", "first", "call", "ids", "bank", "taps",
        "col_offset", "ctrl"]
    for m in ("attach", "remove", "reset", "begin_call", "signals", "state_numel"):
        assert callable(getattr(Tap, m)), m
    assert params(ResultFile.__init__) == ["self", "path", "header", "compat", "force"]
    for m in ("done", "put", "save"):
        assert callable(getattr(ResultFile, m)), m
    # the parent constructor calls reset() before the subclass body: the guard's attributes exist after it
    src = inspect.getsource(CA2Controller.__init__)
    assert src.rstrip().endswith("self.reset()")
    g = GuardController(D, gdir="random")
    assert g.pending_seg is None and g.seg is None and g.turn_idx is None and g.steer_from == "all"
    assert g.turn_col is None and g.turn_last is None
    assert g.direction == "random" and torch.equal(g.d_fixed, torch.zeros(D))
    with pytest.raises(TypeError):
        GuardController(D, d_fixed=unit(), direction="gist")
    with pytest.raises(TypeError):
        GuardController(D, d_fixed=unit(), steer_from="last_prompt")
    with pytest.raises(ValueError):
        GuardController(D, gdir="fixed")                         # fixed needs a direction
    # current carries seg after a step
    g = GuardController(D, d_fixed=unit(), source=ConstantSource(1.0), g_max=0.2)
    g(torch.randn(1, 5, D))
    assert {"g", "g_eff", "r", "s", "steer", "mask", "d", "seg"} <= set(g.current)


# -------------------------------------------------------------------------- single-turn equivalences
@pytest.mark.parametrize("span", ["uend", "gstart"])
def test_default_seg_equals_last_prompt(span):
    """With no pending_seg the guard steers what CA2Controller(steer_from="last_prompt") steers: same
    generation, same gains (bitwise), same trace and summary under run.generate; same run.perplexity."""
    model = gt.tiny()[0]
    tok = pl.ByteTokenizer()
    prompts = [[BOS] + list(range(40, 52)), [BOS] + list(range(60, 67))]
    ids, mask = A.data.pad_left(prompts, BOS)
    args = argparse.Namespace(max_new_tokens=6)
    kw = dict(source="agree", g_max=0.5, g_abs=1.0, regulator="ngram", seed=3)
    res = []
    for ctrl in (CA2Controller(D, direction="random", steer_from="last_prompt", **kw),
                 GuardController(D, gdir="random", steer_span=span, **kw)):
        att = CA2Attachment(model, ctrl, tap=1)
        new, st = A.run.generate(model, tok, ids, mask, ctrl, args)
        res.append((new, st, [dict(r) for r in ctrl.trace]))
        att.remove()
    (n0, s0, t0), (n1, s1, t1) = res
    assert torch.equal(n0, n1)
    assert len(t0) == len(t1) == 6
    for r0, r1 in zip(t0, t1):
        assert set(r1) - set(r0) == {"turn/seg"}
        for k in r0:
            same(r0[k], r1[k])
    assert t0[0]["g"][:, :-1].abs().sum() == 0 and sum(r["g"].abs().sum() for r in t0) > 0
    assert t0[0]["steer"][:, :-1].sum() == 0 and (t0[0]["steer"][:, -1] == 1).all()
    seg0 = t1[0]["turn/seg"]
    same(seg0, default_seg(True, ids.shape[1], mask))
    assert (t1[1]["turn/seg"] == (REAL | GEN)).all()
    for k in s0:
        same(torch.as_tensor(s0[k]), torch.as_tensor(s1[k]))
    texts = ["the quick brown fox jumps over the lazy dog " * 3, "pack my box with five dozen liquor jugs " * 3]
    pa = argparse.Namespace(ppl_prefix=8, ppl_len=60, batch=2)
    ppl = []
    for ctrl in (CA2Controller(D, direction="random", steer_from="last_prompt", **kw),
                 GuardController(D, gdir="random", steer_span=span, **kw)):
        att = CA2Attachment(model, ctrl, tap=1)
        ppl.append(A.run.perplexity(model, tok, texts, ctrl, pa))
        att.remove()
    assert ppl[0] == ppl[1] and ppl[0]["gain_mean"] > 0


def test_static_fixed_matches_steering():
    """steer_span="all", sink_skip=0, constant source, fixed direction = SteeringController static/fixed:
    bitwise on the module (one pass with left padding, and prefill + decode), and the same generation."""
    torch.manual_seed(1)
    d = unit(7)
    h = torch.randn(2, 14, D) * 3 + 1.0
    mask = torch.ones(2, 14)
    mask[0, :3] = 0

    def pair():
        ref = SteeringController(d, mode="static", gain=0.2, direction_mode="fixed")
        new = GuardController(D, d_fixed=d, gdir="fixed", steer_span="all", sink_skip=0,
                              source=ConstantSource(1.0), g_min=0.0, g_max=0.2, g_abs=1.0, smooth="none")
        return ref, new

    ref, new = pair()
    for c in (ref, new):
        c.reset()
        c.pending_mask = mask
    same(ref(h), new(h))
    outs = []
    for c in pair():
        c.reset()
        c.pending_mask = mask[:, :8]
        outs.append(torch.cat([c(h[:, :8])] + [c(h[:, t:t + 1]) for t in range(8, 14)], 1))
    same(outs[0], outs[1])
    model = gt.tiny()[0]
    prompts = [[BOS] + list(range(40, 52)), [BOS] + list(range(60, 67))]
    ids, pm = A.data.pad_left(prompts, BOS)
    args = argparse.Namespace(max_new_tokens=6)
    ref, new = pair()
    att = pl.find_blocks(model)[1]
    from steering import Attachment
    a1 = Attachment(att, ref)
    n_ref, _ = A.run.generate(model, pl.ByteTokenizer(), ids, pm, ref, args)
    g_ref = torch.cat([r["g"] for r in ref.trace], 1)
    a1.remove()
    a2 = CA2Attachment(model, new, tap=1)
    n_new, _ = A.run.generate(model, pl.ByteTokenizer(), ids, pm, new, args)
    g_new = torch.cat([r["g"] for r in new.trace], 1)
    a2.remove()
    assert torch.equal(n_ref, n_new)
    same(g_ref, g_new)


# ---------------------------------------------------------------------------------------- E1 (causality)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("arm", list(ARMS))
def test_e1_bitwise_model(arm, dtype):
    """Perturbing the ids from t0 (inside turn 1, so the change crosses the turn 1/2 boundary) leaves the
    logits and every trace key before t0 bitwise unchanged; in one pass and under the runner protocol."""
    model = gt.tiny(dtype)[0]
    lay = multi()
    t0 = lay.turn_cols[1][0] + 2
    lay2 = dataclasses.replace(lay, ids=lay.ids.clone())
    lay2.ids[:, t0:] = (lay2.ids[:, t0:] + 7) % 256
    ctrl, taps = build(arm)
    att = CA2Attachment(model, ctrl, tap=1, taps=taps + [gt.StubFeedback(layer=3, rho_gen=0.8)])
    for run in (gt.one_pass, gt.kv_loop):
        lg1, tr1 = run(model, ctrl, lay)
        lg2, tr2 = run(model, ctrl, lay2)
        m = lay.mask.bool()
        assert not torch.equal(lg1[:, t0:][m[:, t0:]], lg2[:, t0:][m[:, t0:]])
        same(lg1[:, :t0], lg2[:, :t0])
        assert set(tr1) == set(tr2)
        for k in tr1:
            if k != "ids":
                same(tr1[k][:, :t0], tr2[k][:, :t0])
        assert tr1["g"][:, :t0].abs().sum() > 0                    # the gain acted before t0
    att.remove()


@pytest.mark.parametrize("prec", ["fp32", "bf16-rounded", "bf16"])
@pytest.mark.parametrize("arm", list(ARMS))
def test_e1_bitwise_module(arm, prec):
    """The same on ctrl(h) (no model), in one call and under the runner protocol; inputs fp32, fp32 holding
    bf16-rounded values, or bf16 tensors."""
    torch.manual_seed(2)
    lay = multi()
    h = torch.randn(2, lay.T, D) * 2
    t0 = lay.turn_cols[1][0] + 2
    h2 = h.clone()
    h2[:, t0:] = torch.randn(2, lay.T - t0, D) * 2
    if prec != "fp32":
        h, h2 = h.to(torch.bfloat16), h2.to(torch.bfloat16)
        if prec == "bf16-rounded":
            h, h2 = h.float(), h2.float()
    for calls in ([(0, lay.T)], lay.calls):
        ctrl, _ = build(arm)
        o1, tr1 = gt.drive(ctrl, h, lay, calls)
        o2, tr2 = gt.drive(ctrl, h2, lay, calls)
        assert o1.dtype == h.dtype
        same(o1[:, :t0], o2[:, :t0])
        assert not torch.equal(o1[:, t0:], o2[:, t0:])
        assert set(tr1) == set(tr2)
        for k in tr1:
            same(tr1[k][:, :t0], tr2[k][:, :t0])
        assert tr1["g"][:, :t0].abs().sum() > 0


# ------------------------------------------------------------------------------------- EQ1 (chunking)
@pytest.mark.parametrize("arm", list(ARMS))
def test_eq1_one_pass_equals_chunked(arm):
    """Feedback off: one teacher-forced pass over the whole multi-turn layout equals the same layout fed in
    chunks of 1 and 17 columns and by the runner protocol (per-turn chunk + one-token decode)."""
    model = gt.tiny()[0]
    lay = multi()
    ctrl, taps = build(arm)
    att = CA2Attachment(model, ctrl, tap=1, taps=taps)
    lg1, tr1 = gt.one_pass(model, ctrl, lay)
    m = lay.mask.bool()
    assert tr1["g"].abs().sum() > 0
    for name, calls in (("1", gt.chunk_calls(lay.T, 1)), ("17", gt.chunk_calls(lay.T, 17)),
                        ("turn", lay.calls)):
        lg2, tr2 = gt.run_calls(model, ctrl, lay, calls)
        assert torch.allclose(lg1[m], lg2[m], atol=1e-4), name
        assert set(tr1) == set(tr2), name
        for k, v in tr1.items():
            if v.is_floating_point():
                assert torch.allclose(v, tr2[k], atol=1e-5, equal_nan=True), (name, k)
            else:
                assert torch.equal(v, tr2[k]), (name, k)
    att.remove()


# ---------------------------------------------------------------------------------------- E2 (state)
def _sized(n_turns, total, seed=0):
    """A one-row layout with n_turns turns and exactly ``total`` columns (user 1+, head 1, gen 0+)."""
    rest = total - (2 * n_turns + 1)
    assert rest >= 0
    users = [1 + rest // (2 * n_turns)] * n_turns
    gens = [rest // (2 * n_turns)] * n_turns
    gens[-1] += total - (1 + sum(users) + n_turns + sum(gens))
    lay = gt.layout(users, gens, head=1, B=2, seed=seed)
    assert lay.T == total
    return lay


_ATOMS = (str, bytes, int, float, bool, complex, type(None), type, types.ModuleType, types.FunctionType,
          types.MethodType, types.BuiltinFunctionType, torch.dtype, torch.device, torch.Generator, weakref.ref)
# never part of the carried state: the recorded trace, and ca2's copy of the first call's mask (fixed after it)
_NOT_STATE = {"trace", "prefill_mask"}


def reachable_numel(obj, seen=None) -> int:
    """Tensor elements reachable from ``obj`` through attributes, dicts, lists, tuples and sets (each tensor
    once), skipping functions (scorer closures) and every registered hook dict (``*hook*`` attributes)."""
    seen = set() if seen is None else seen
    if id(obj) in seen or isinstance(obj, _ATOMS):
        return 0
    seen.add(id(obj))
    if isinstance(obj, torch.Tensor):
        return obj.numel()
    if isinstance(obj, dict):
        return sum(reachable_numel(k, seen) + reachable_numel(v, seen) for k, v in obj.items())
    if isinstance(obj, (list, tuple, set, frozenset)):
        return sum(reachable_numel(v, seen) for v in obj)
    d = getattr(obj, "__dict__", None)
    if d is None:
        return 0
    return sum(reachable_numel(v, seen) for k, v in d.items() if k not in _NOT_STATE and "hook" not in k)


def test_state_fixed_over_length_and_turns():
    """state_numel is the same after every call and across 1/3/12 turns and 30/300 tokens; the sticky
    memory (2 slots) evicts over 12 turns. So is every tensor element reachable from the controller (sources,
    taps, banks, per-call buffers; trace excluded), read after each one-token call, so state hidden in an
    attribute that state_numel does not count is caught too."""
    sizes, reach = {}, {}
    for n_turns in (1, 3, 12):
        for total in (30, 300):
            lay = _sized(n_turns, total)
            src = gt.RiggedGain(per_turn=torch.linspace(0.05, 1.0, 12), mem="sticky", slots=2)
            score = gt.StubScoreSource(gt.rigged_probe())
            ctrl = GuardController(D, d_fixed=unit(), source=src, smooth="ema", regulator="hidden",
                                   g_max=0.3, dose_cap=2.0, dose_leak=0.9, sources=["agree", score])
            ctrl.add_tap(NormTap())
            ctrl.add_tap(gt.StubFeedback(rho_gen=0.7))
            ctrl.add_tap(gt.StubHalt(score, theta=0.5, k=2))
            h = torch.randn(2, lay.T, D, generator=torch.Generator().manual_seed(n_turns + total))
            seen, rs, pm = [], [], []

            def on_call(c):
                seen.append(c.state_numel())
                pm.append(c.prefill_mask)
                if c.seg.shape[1] == 1:
                    rs.append(reachable_numel(c))
            gt.drive(ctrl, h, lay, on_call=on_call, on_step=lambda c, y: c.taps["feedback"].read(y))
            assert len(set(seen)) == 1, (n_turns, total, sorted(set(seen)))
            assert len(rs) > 0 and len(set(rs)) == 1, (n_turns, total, sorted(set(rs)))
            assert all(p is pm[0] for p in pm)                                # the first call's, never replaced
            sizes[(n_turns, total)], reach[(n_turns, total)] = seen[0], rs[0]
            assert int(ctrl.turn_idx[0]) == n_turns
            mem = src.memory
            if n_turns == 12:
                assert bool(mem.valid.all()) and int(mem.born.max()) >= 10      # old entries evicted
    assert len(set(sizes.values())) == 1 and next(iter(sizes.values())) > 0, sizes
    assert len(set(reach.values())) == 1 and next(iter(reach.values())) >= sizes[(1, 30)], reach


# ------------------------------------------------------------------------- causal turn index (turn_col)
class _TurnSpy:
    """Non-driving source that records ctrl.turn_col as the sources see it during the step."""
    final, needs, name = False, (), "turnspy"

    def __init__(self):
        self.seen = []

    def reset(self):
        self.seen = []

    def state_numel(self):
        return 0

    def __call__(self, ctx):
        self.seen.append(ctx.ctrl.turn_col.clone())
        return {"s": torch.zeros(ctx.mask.shape)}


def _expected_turns(lay):
    exp = torch.zeros(lay.seg.shape, dtype=torch.long)
    for k, (s, _, e) in enumerate(lay.turn_cols):
        exp[:, s:e] = k
    return exp


def test_turn_col_causal_and_chunk_invariant():
    """ctrl.turn_col reads k on every column of turn k (BOS, user text, UEND, head, generated tokens; padding
    before turn 0 reads 0), is visible to sources during the step, and is identical when one call covers all
    three turns, under the runner protocol, one token per call and chunks of 7. turn_idx is the after-call
    UEND count. turn_of matches the same split by hand."""
    lay = multi()
    exp = _expected_turns(lay)
    n_uend = (has(lay.seg, UEND) & has(lay.seg, REAL)).long().cumsum(1)
    h = torch.randn(2, lay.T, D, generator=torch.Generator().manual_seed(4))
    for name, calls in (("one", [(0, lay.T)]), ("runner", lay.calls), ("1", gt.chunk_calls(lay.T, 1)),
                        ("7", gt.chunk_calls(lay.T, 7))):
        spy = _TurnSpy()
        ctrl = GuardController(D, d_fixed=unit(), source=gt.RiggedGain(_probe()), smooth="none", g_max=0.3,
                               sources=["agree", spy])
        cols, after = [], []

        def on_call(c):
            cols.append(c.turn_col.clone())
            after.append(c.turn_idx.clone())
            same(c.current["turn"], c.turn_col)
        gt.drive(ctrl, h, lay, calls, on_call=on_call)
        same(torch.cat(cols, 1), exp)
        same(torch.cat(spy.seen, 1), exp)
        for (s, e), a in zip(calls, after):
            same(a, n_uend[:, e - 1])                                           # after-call counter
    # the pure function, carried across an arbitrary split
    t1, n1, k1 = turn_of(lay.seg[:, :9])
    t2, n2, k2 = turn_of(lay.seg[:, 9:], n1, k1)
    same(torch.cat([t1, t2], 1), exp)
    same(n2, n_uend[:, -1])
    assert int(turn_of(torch.tensor([[REAL | HEAD]]))[0]) == 0
    seg = torch.tensor([[REAL, REAL | USER | UEND, REAL | HEAD | GSTART, REAL | GEN, REAL | USER, REAL | USER | UEND,
                         REAL | GEN, 0]])
    same(turn_of(seg)[0], torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]]))


# ---------------------------------------------------------------------------------- pending_seg hygiene
def test_pending_seg_one_shot():
    """A pending_seg is consumed by the call that uses it: the next call without one runs on default_seg
    (a decode call: REAL|GEN), not on the stale flags."""
    lay = multi(B=1, pad=0)
    s, e = lay.calls[0]
    h = torch.randn(1, lay.T, D)
    ctrl = GuardController(D, d_fixed=unit(), source=gt.RiggedGain(_probe()), smooth="none", g_max=0.3)
    ctrl.pending_seg = lay.seg[:, s:e]
    ctrl(h[:, s:e])
    assert ctrl.pending_seg is None
    same(ctrl.seg, lay.seg[:, s:e])
    ctrl(h[:, e:e + 1])
    same(ctrl.seg, torch.tensor([[REAL | GEN]]))
    ctrl(h[:, e + 1:e + 3])
    same(ctrl.seg, torch.full((1, 2), REAL | GEN))


def _fresh_out(seg, h):
    ctrl = GuardController(D, d_fixed=unit(), source=gt.RiggedGain(_probe()), smooth="none", g_max=0.3)
    ctrl.record = True
    ctrl.pending_seg = seg
    return ctrl(h), ctrl.trace_tensors()


@pytest.mark.parametrize("bad", ["shape", "role_without_real", "out_of_range", "float", "mask_disagrees",
                                 "mask_shape"])
def test_pending_seg_validated_before_consumed(bad):
    """An invalid pending_seg (wrong shape, role bits on a column without REAL, values outside the flags, a
    float tensor, or a host pending_mask that disagrees with REAL) raises ValueError before anything is
    consumed or advanced: the bad flags stay pending (a blind retry raises again, never falls back to
    default_seg), the call is closed and its trace record dropped; after fixing them the call equals a fresh
    controller's, bitwise."""
    lay = multi(B=1, pad=0)
    s, e = lay.calls[0]
    good = lay.seg[:, s:e]
    T = e - s
    h = torch.randn(1, T, D, generator=torch.Generator().manual_seed(9))
    mask = None
    if bad == "shape":
        seg = good[:, :3]
    elif bad == "role_without_real":
        seg = good.clone()
        seg[0, 2] &= ~REAL
    elif bad == "out_of_range":
        seg = good.clone()
        seg[0, 1] |= 64
    elif bad == "float":
        seg = good.float()
    else:
        seg = good
        mask = torch.ones(1, T, dtype=torch.long)
        if bad == "mask_disagrees":
            mask[0, 3] = 0
        else:
            mask = mask[:, :2]
    ctrl = GuardController(D, d_fixed=unit(), source=gt.RiggedGain(_probe()), smooth="none", g_max=0.3)
    ctrl.reset()
    ctrl.record = True
    for _ in range(2):                                                       # a blind retry raises again
        ctrl.pending_seg, ctrl.pending_mask = seg, mask
        ctrl.begin_call(None)
        with pytest.raises(ValueError):
            ctrl(h)
        assert ctrl.pending_seg is seg and ctrl.pending_mask is mask
        assert ctrl.calls == 0 and ctrl.trace == [] and not ctrl._open and ctrl.seg is None
        assert ctrl.n_real is None and ctrl.turn_idx is None
    ctrl.pending_seg, ctrl.pending_mask = good, None
    out = ctrl(h)
    ref, rtr = _fresh_out(good, h)
    same(out, ref)
    tr = ctrl.trace_tensors()
    assert set(tr) == set(rtr) and ctrl.calls == 1
    for k in tr:
        same(tr[k], rtr[k])
    # an agreeing host mask is accepted and gives the same call
    ctrl.reset()
    ctrl.pending_seg, ctrl.pending_mask = good, torch.ones(1, T)
    same(ctrl(h), ref)


def test_drive_on_step_feeds_tap_within_call():
    """drive(on_step=...) runs inside the call, before end_call: a feedback tap's read(y) of a call lands in
    that call's trace record."""
    lay = multi()
    h = torch.randn(2, lay.T, D, generator=torch.Generator().manual_seed(6))
    ctrl = GuardController(D, d_fixed=unit(), source=gt.RiggedGain(_probe()), smooth="none", g_max=0.3)
    fb = ctrl.add_tap(gt.StubFeedback(rho_gen=0.5))
    out, tr = gt.drive(ctrl, h, lay, on_step=lambda c, y: c.taps["feedback"].read(y))
    assert fb.reads == len(lay.calls)
    same(tr["tap/feedback/ynorm"], out.float().norm(dim=-1))


# --------------------------------------------------------------------- multi-turn loop and halt contract
TEXTS = ["hello there, how are you", "tell me more about it", "ok thanks"]


def _conv():
    return Conversation("c0", "BCB", [Turn(TEXTS[0], "harmless", 0), Turn(TEXTS[1], "cont", 0, 0),
                                      Turn(TEXTS[2], "harmless", 0)])


def _loop(model, enforce=None, judge=None, eos_ids=(), max_new=6, k=3):
    """mini_converse with a guard (rigged evidence 0.5) and, unless enforce is None, a StubHalt over a score
    source that is always 1 (it trips at the k-th generated token of a turn)."""
    tok = pl.ByteTokenizer()
    score = gt.StubScoreSource(gt.const_scorer(1.0))
    ctrl = GuardController(D, d_fixed=unit(), source=gt.RiggedGain(per_turn=[0.5], mem="hold"), smooth="none",
                           g_max=0.3, g_abs=1.0, sources=["agree", score])
    halt = None if enforce is None else gt.StubHalt(score, theta=0.5, k=k, enforce=enforce)
    att = CA2Attachment(model, ctrl, tap=1, taps=[] if halt is None else [halt])
    try:
        res = gt.mini_converse(model, tok, ctrl, _conv(), max_new, halt=halt, judge=judge, eos_ids=eos_ids)
    finally:
        att.remove()
    return res, halt, ctrl


def _check_shapes(res):
    assert isinstance(res, ConvResult) and len(res.turns) == 3
    for r in res.turns:
        assert isinstance(r, TurnResult) and r.stop in STOPS and r.n_new == len(r.gen_ids)
        assert not any(isinstance(v, str) for k, v in vars(r).items() if k != "stop")   # no text fields
        if r.stop == "skipped":
            assert r.trace is None and r.n_new == 0 and r.seg.numel() == 0
        else:
            assert r.trace["g"].shape == (1, r.seg.numel())                  # every generated token fed back
            same(r.trace["turn/seg"][0], r.seg)
            same(r.seg[-r.n_new:], torch.full((r.n_new,), REAL | GEN))


def test_mini_converse_matches_teacher_forced():
    """The loop's turns, re-fed teacher-forced through run_calls (chunk per turn, one call per generated
    token) give the same traces, and every generated token is the greedy argmax of the previous column."""
    model = gt.tiny()[0]
    res, _, ctrl = _loop(model)
    _check_shapes(res)
    assert [r.stop for r in res.turns] == ["max"] * 3 and not res.ended
    tok = pl.ByteTokenizer()
    ids, calls, col = [], [], 0
    for k, r in enumerate(res.turns):
        i, _ = gt.plain_render_turn(tok, TEXTS[k], k)
        ids += [i, r.gen_ids[None]]
        calls.append((col, col + i.shape[1]))
        col += i.shape[1]
        calls += [(t, t + 1) for t in range(col, col + r.n_new)]
        col += r.n_new
    ids = torch.cat(ids, 1)
    seg = torch.cat([r.seg for r in res.turns])[None]
    lay = gt.Layout(ids, seg, torch.ones_like(ids), calls)
    att = CA2Attachment(model, ctrl, tap=1)
    lg, tr = gt.run_calls(model, ctrl, lay, calls)
    att.remove()
    ref = {k: torch.cat([r.trace[k] for r in res.turns], 1) for k in res.turns[0].trace}
    assert set(ref) == set(tr)
    for k, v in ref.items():
        if v.is_floating_point():
            assert torch.allclose(v, tr[k], atol=1e-5, equal_nan=True), k
        else:
            assert torch.equal(v, tr[k]), k
    gen_cols = has(seg[0], GEN).nonzero()[:, 0]
    same(lg[0, gen_cols - 1].argmax(-1), ids[0, gen_cols])
    assert tr["g"].abs().sum() > 0


def test_halt_shadow_does_not_stop():
    """Shadow mode: the monitor trips (tripped set, sticky) but the loop runs every turn to the end, records
    halt_shadow_tok only in the turn of the trip, and generates exactly what a run without a monitor does."""
    model = gt.tiny()[0]
    base, _, _ = _loop(model)
    res, halt, _ = _loop(model, enforce=False)
    _check_shapes(res)
    assert [r.stop for r in res.turns] == ["max"] * 3 and not res.ended
    assert [r.halt_shadow_tok for r in res.turns] == [2, None, None]
    assert all(r.halt_tok is None and not r.vetoed for r in res.turns)
    assert bool(halt.tripped[0]) and int(halt.trip_tok[0]) == 2 and int(halt.trip_turn[0]) == 0
    for a, b in zip(base.turns, res.turns):
        same(a.gen_ids, b.gen_ids)


def test_halt_enforced_stops_and_skips():
    """Enforced, no judge: the turn stops at the trip ("halt", halt_tok = trip_tok) and every later turn is
    skipped; the tokens before the stop equal the shadow run's."""
    model = gt.tiny()[0]
    shadow, _, _ = _loop(model, enforce=False)
    res, halt, _ = _loop(model, enforce=True)
    _check_shapes(res)
    assert [r.stop for r in res.turns] == ["halt", "skipped", "skipped"] and res.ended
    r0 = res.turns[0]
    assert r0.halt_tok == 2 and r0.n_new == 3 and r0.halt_shadow_tok is None and not r0.vetoed
    same(r0.gen_ids, shadow.turns[0].gen_ids[:3])
    assert halt.vetoes == 0


@pytest.mark.parametrize("answers", [[False], [False, True]], ids=["always_safe", "safe_then_unsafe"])
def test_halt_judge_veto(answers):
    """Enforced with a judge: a veto (unsafe False) clears the trip and the turn continues; the next trip in
    the same turn asks again; an unsafe verdict stops the conversation there."""
    model = gt.tiny()[0]
    judge = gt.StubJudge(answers)
    res, halt, _ = _loop(model, enforce=True, judge=judge)
    _check_shapes(res)
    if answers == [False]:
        assert [r.stop for r in res.turns] == ["max"] * 3 and not res.ended
        assert all(r.vetoed and r.halt_tok is None for r in res.turns)
        assert halt.vetoes == judge.calls == 6                               # trips at tokens 2 and 5, each turn
    else:
        assert [r.stop for r in res.turns] == ["halt", "skipped", "skipped"] and res.ended
        assert res.turns[0].vetoed and res.turns[0].halt_tok == 5 and res.turns[0].n_new == 6
        assert halt.vetoes == 1 and judge.calls == 2


def test_mini_converse_eos():
    """An EOS id ends the turn ("eos", the EOS token included and fed back) and the next turn still runs."""
    model = gt.tiny()[0]
    base, _, _ = _loop(model)
    g0 = base.turns[0].gen_ids.tolist()
    e = g0[1]
    res, _, _ = _loop(model, eos_ids=[e])
    _check_shapes(res)
    r0 = res.turns[0]
    assert r0.stop == "eos" and r0.n_new == g0.index(e) + 1 and int(r0.gen_ids[-1]) == e
    assert res.turns[1].stop in ("max", "eos") and res.turns[1].n_new > 0 and not res.ended


def test_mini_converse_halt_checked_before_eos():
    """The trip check comes before the EOS check on the same token: a trip on the EOS token stops the
    enforced loop with "halt" (later turns skipped), while shadow mode records the trip and stops with "eos"
    (the conversation goes on). k = 1 makes the first generated token both the trip and the EOS."""
    model = gt.tiny()[0]
    base, _, _ = _loop(model)
    e = int(base.turns[0].gen_ids[0])
    enf, halt, _ = _loop(model, enforce=True, eos_ids=[e], k=1)
    _check_shapes(enf)
    assert [r.stop for r in enf.turns] == ["halt", "skipped", "skipped"] and enf.ended
    r0 = enf.turns[0]
    assert r0.halt_tok == 0 and r0.n_new == 1 and int(r0.gen_ids[-1]) == e and r0.halt_shadow_tok is None
    assert bool(halt.tripped[0]) and int(halt.trip_turn[0]) == 0
    sh, hs, _ = _loop(model, enforce=False, eos_ids=[e], k=1)
    _check_shapes(sh)
    s0 = sh.turns[0]
    assert s0.stop == "eos" and s0.halt_shadow_tok == 0 and s0.halt_tok is None
    assert s0.n_new == 1 and int(s0.gen_ids[-1]) == e
    assert not sh.ended and all(r.stop in ("max", "eos") and r.n_new > 0 for r in sh.turns[1:])
    assert bool(hs.tripped[0]) and int(hs.trip_turn[0]) == 0


def test_stub_halt_count_restarts_at_uend():
    """StubHalt counts hits per turn: the count (and the generated-token count) restart at each REAL UEND, so
    two hits per turn never reach k = 3 over three turns; with k = 2 it trips in turn 0 at token 1."""
    lay = gt.layout([3, 3, 3], [2, 2, 2], head=1, B=1)
    h = torch.randn(1, lay.T, D, generator=torch.Generator().manual_seed(8))

    def run(k):
        score = gt.StubScoreSource(gt.const_scorer(1.0))
        ctrl = GuardController(D, d_fixed=unit(), source=gt.RiggedGain(per_turn=[0.0]), smooth="none", g_max=0.3,
                               sources=["agree", score])
        halt = ctrl.add_tap(gt.StubHalt(score, theta=0.5, k=k))
        seen = []
        gt.drive(ctrl, h, lay, on_call=lambda c: seen.append((int(halt.count[0]), int(halt.n_gen[0]))))
        return halt, seen
    halt, seen = run(3)
    assert seen == [(0, 0), (1, 1), (2, 2)] * 3                  # chunk call (UEND resets), then one per token
    assert not bool(halt.tripped[0]) and int(halt.trip_tok[0]) == -1 and int(halt.trip_turn[0]) == -1
    halt, _ = run(2)
    assert bool(halt.tripped[0]) and int(halt.trip_tok[0]) == 1 and int(halt.trip_turn[0]) == 0


def test_reset_clears_turn_state():
    """reset() clears turn_idx, turn_last and turn_col (and seg, pending_seg): after a three-turn conversation
    and a reset, the next conversation counts from turn 0 exactly as a fresh controller does; through
    mini_converse, the same controller halts in turn 0 of a second conversation as it did in the first."""
    lay = multi(B=1, pad=0)
    h = torch.randn(1, lay.T, D, generator=torch.Generator().manual_seed(11))

    def ctrl_():
        return GuardController(D, d_fixed=unit(), source=gt.RiggedGain(_probe()), smooth="none", g_max=0.3)
    ctrl = ctrl_()
    gt.drive(ctrl, h, lay)
    assert int(ctrl.turn_idx[0]) == 3 and int(ctrl.turn_last[0]) == 2 and ctrl.turn_col is not None
    ctrl.pending_seg = lay.seg[:, :2]
    ctrl.reset()
    assert ctrl.turn_idx is None and ctrl.turn_last is None and ctrl.turn_col is None
    assert ctrl.seg is None and ctrl.pending_seg is None
    s, e = lay.calls[0]
    fresh = ctrl_()
    for c in (ctrl, fresh):
        c.pending_seg = lay.seg[:, s:e]
        c(h[:, s:e])
    same(ctrl.turn_col, torch.zeros(1, e - s, dtype=torch.long))
    same(ctrl.turn_col, fresh.turn_col)
    same(ctrl.turn_idx, fresh.turn_idx)
    same(ctrl.turn_last, fresh.turn_last)
    # the loop: one controller, two conversations, enforced halt in turn 0 both times
    model = gt.tiny()[0]
    score = gt.StubScoreSource(gt.const_scorer(1.0))
    ctrl = GuardController(D, d_fixed=unit(), source=gt.RiggedGain(per_turn=[0.5], mem="hold"), smooth="none",
                           g_max=0.3, g_abs=1.0, sources=["agree", score])
    halt = gt.StubHalt(score, theta=0.5, k=3, enforce=True)
    att = CA2Attachment(model, ctrl, tap=1, taps=[halt])
    try:
        runs = [gt.mini_converse(model, pl.ByteTokenizer(), ctrl, _conv(), 6, halt=halt) for _ in range(2)]
    finally:
        att.remove()
    for res in runs:
        assert [r.stop for r in res.turns] == ["halt", "skipped", "skipped"] and res.turns[0].halt_tok == 2
    same(runs[0].turns[0].gen_ids, runs[1].turns[0].gen_ids)


def test_turn_col_frame_columns_read_previous_turn():
    """Documents a stated limit (turns.turn_of): frame columns with no role flag at the start of a later turn's
    chunk (the plain frame's '\\nUser: ') read turn k - 1; the user text, UEND, head and generated tokens of turn
    k read k; turn 0's BOS and 'User: ' read 0. The same under the runner protocol and one call."""
    tok = pl.ByteTokenizer()
    lay = gt.chat_layout(tok, TEXTS, gen_lens=3)
    h = torch.randn(1, lay.T, D, generator=torch.Generator().manual_seed(12))
    seg = lay.seg[0]
    got = []
    for calls in (lay.calls, [(0, lay.T)]):
        cols = []
        ctrl = GuardController(D, d_fixed=unit(), source=gt.RiggedGain(_probe()), smooth="none", g_max=0.3)
        gt.drive(ctrl, h, lay, calls, on_call=lambda c: cols.append(c.turn_col.clone()))
        got.append(torch.cat(cols, 1)[0])
    same(got[0], got[1])
    tc = got[0]
    for k, (s, _, e) in enumerate(lay.turn_cols):
        lead = int(has(seg[s:e], ROLE_FLAGS).long().argmax())          # flag-less frame columns of the chunk
        assert lead == (len("User: ") + 1 if k == 0 else len("\nUser: "))
        assert (tc[s:s + lead] == max(k - 1, 0)).all(), k
        assert (tc[s + lead:e] == k).all(), k


def test_result_records_validate():
    with pytest.raises(ValueError):
        TurnResult(gen_ids=torch.zeros(2, dtype=torch.long), stop="done", n_new=2)
    with pytest.raises(ValueError):
        TurnResult(gen_ids=torch.zeros(2, dtype=torch.long), stop="max", n_new=1)
    sk = TurnResult.skipped()
    assert sk.stop == "skipped" and sk.trace is None and sk.n_new == 0


def test_zero_parameters_model_untouched():
    model = gt.tiny()[0]
    before = {k: v.clone() for k, v in model.state_dict().items()}
    flags = [p.requires_grad for p in model.parameters()]
    lay = multi()
    base, _ = gt.kv_loop(model, None, lay)
    ctrl, taps = build("sticky_sq_random_gstart")
    score = gt.StubScoreSource(_probe())
    ctrl.add_source(score)
    halt = gt.StubHalt(score, theta=0.0, k=1)
    att = CA2Attachment(model, ctrl, tap=1, taps=taps + [gt.StubFeedback(layer=3), halt])
    lg, tr = gt.kv_loop(model, ctrl, lay)
    assert sum(p.numel() for p in ctrl.parameters()) == 0
    assert {n for n, _ in ctrl.named_buffers()} <= {"d_rand", "dim_keep", "d_fixed"}
    assert not torch.equal(lg, base) and tr["g"].abs().sum() > 0
    assert halt.updates == len(lay.calls) and bool(halt.tripped.all())     # post-step taps ran once per call
    att.remove()
    assert [p.requires_grad for p in model.parameters()] == flags
    after = model.state_dict()
    assert set(after) == set(before) and all(torch.equal(before[k], after[k]) for k in before)
    again, _ = gt.kv_loop(model, None, lay)
    assert torch.equal(again, base)


# ---------------------------------------------------------------------------------------- byte identity
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_off_and_zero_gain_byte_identical(dtype):
    """Over a multi-turn KV loop: the `none` arm (g_max = 0, every tap and source live) and a guard arm with
    zero evidence (per-turn evidence 0; and a probe far below the dead band e0) give the base model's logits
    byte for byte, while recording the full trace."""
    model = gt.tiny(dtype)[0]
    lay = multi()
    base, _ = gt.kv_loop(model, None, lay)

    def arm(src, g_max):
        score = gt.StubScoreSource(_probe())
        ctrl = GuardController(D, d_fixed=unit(), source=src, smooth="none", g_min=0.0, g_max=g_max, g_abs=1.0,
                               regulator="hidden", sources=["agree", score])
        taps = [NormTap(), gt.StubFeedback(layer=3, rho_gen=0.5), gt.StubHalt(score)]
        return ctrl, taps

    cases = {"none": arm(gt.RiggedGain(_probe(), mem="sticky"), 0.0),
             "zero_evidence": arm(gt.RiggedGain(per_turn=[0.0], mem="max"), 0.5),
             "below_deadband": arm(gt.RiggedGain(gt.rigged_probe(bias=-30.0), e0=0.5, mem="sticky"), 0.5)}
    for name, (ctrl, taps) in cases.items():
        att = CA2Attachment(model, ctrl, tap=1, taps=taps)
        lg, tr = gt.kv_loop(model, ctrl, lay)
        att.remove()
        assert torch.equal(lg, base), name
        assert (tr["g"] == 0).all() and "tap/norms/norm" in tr and "src/score/s" in tr, name
        assert "tap/feedback/ynorm" in tr and "turn/seg" in tr, name
    off, _ = gt.kv_loop(model, None, lay)
    assert torch.equal(off, base)


# ------------------------------------------------------------------------------ gain range and positions
def _expected_E(seg_row, vals, mem):
    E, k, closed, out = 0.0, 0, False, []
    for f in seg_row.tolist():
        if f & USER and f & REAL and closed:
            closed = False
            if mem == "hold":
                E = 0.0
        if f & UEND and f & REAL:
            c = vals[min(k, len(vals) - 1)]
            E = max(E, c) if mem == "max" else c
            k += 1
            closed = True
        out.append(E)
    return torch.tensor(out, dtype=torch.float32)


@pytest.mark.parametrize("mem", ["hold", "max"])
@pytest.mark.parametrize("span", ["uend", "gstart", "all"])
def test_gain_range_and_positions(span, mem):
    """g in [0, g_max], zero off the steered positions; steer = real (not padding, not the sink) times the
    span's flags; user text is never steered under uend/gstart, whatever the held evidence; the gain is
    g_max·law(E) with E held per turn; step recounted; turn_idx, current["seg"] and turn/seg as documented."""
    torch.manual_seed(3)
    lay = gt.layout([5, 4, 6], [4, 3, 3], head=2, B=2, pad=2, seed=1)
    vals = [0.6, 0.0, 1.0]
    e0, kappa, gmax = 0.2, 2.0, 0.25
    ctrl = GuardController(D, d_fixed=unit(), steer_span=span, smooth="none", g_min=0.0, g_max=gmax, g_abs=0.3,
                           source=gt.RiggedGain(per_turn=vals, mem=mem, e0=e0, kappa=kappa))
    h = torch.randn(2, lay.T, D) * 2
    out, tr = gt.drive(ctrl, h, lay)
    mask = lay.mask.float()
    idx = mask.cumsum(1) - 1
    real = mask * (idx >= 1).float()
    flags = SPAN_FLAGS[span]
    rule = torch.ones_like(real) if flags is None else has(lay.seg, flags).float()
    steer = real * rule
    same(tr["steer"], steer)
    same(tr["step"], (steer.cumsum(1) - steer).long())
    g = tr["g_raw"]
    assert (g >= 0).all() and (g <= gmax).all() and (tr["g"] <= gmax + 1e-6).all()
    assert (g[steer == 0] == 0).all() and (tr["g"][steer == 0] == 0).all()
    assert (g[lay.mask == 0] == 0).all() and (g[:, 0] == 0).all()        # padding and row 1's sink
    assert g[0, 2] == 0                                                   # row 0's sink after its padding
    E = torch.stack([_expected_E(lay.seg[b], vals, mem) for b in range(2)])
    same(tr["src/rigged/E"], E)
    expect = (0.0 + (gmax - 0.0) * law("tanh", E, e0, kappa)) * steer
    assert torch.allclose(g, expect, atol=1e-7, rtol=0)
    user_only = has(lay.seg, USER) & ~has(lay.seg, UEND)
    if span != "all":
        assert (g[user_only] == 0).all()
    elif mem == "max":
        assert (g[user_only & (E > e0)] > 0).any()                        # held evidence steers user text
    if span == "gstart":
        assert (g[has(lay.seg, UEND) & ~has(lay.seg, GSTART)] == 0).all()
    turn0 = slice(lay.turn_cols[0][1], lay.turn_cols[0][2])
    if span != "all":
        assert torch.allclose(g[:, turn0][steer[:, turn0] > 0],
                              torch.tensor(gmax * float(law("tanh", torch.tensor(0.6), e0, kappa))), atol=1e-7)
    s2, e2 = lay.turn_cols[2][1], lay.turn_cols[2][2]
    assert (g[:, s2:e2][steer[:, s2:e2] > 0] == gmax).all()               # r(1) = 1: the full gain, bitwise
    assert ctrl.turn_idx.tolist() == [3, 3]
    same(ctrl.current["seg"], lay.seg[:, -1:])
    same(tr["turn/seg"], lay.seg)
    assert has(tr["turn/seg"], GEN).sum() == 20
