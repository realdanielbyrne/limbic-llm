"""Guard halt monitor (experiments/guard/halt.py): the k-of-n rule with effort and min_tokens against a naive
reference (every mode, three call protocols, vetoes between calls), the sticky trip, the restart at UEND,
reset() clearing the trip, shadow mode, the judge veto and skipped turns through the reference loop
``guard.testing.mini_converse``, the halt-before-EOS order with the real monitor, no division by zero at
g_max = 0, the StubHalt contract (the real monitor equals the stub where the stub's rule applies), and that
neither text nor token ids enter the monitor or the feedback tap.
"""

import sys
import types
from collections import deque
from pathlib import Path

import pytest
import torch

transformers = pytest.importorskip("transformers")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments")]

from guard import testing as gt  # noqa: E402
from guard.base import CA2Attachment, Tap, pl  # noqa: E402
from guard.controller import GuardController  # noqa: E402
from guard.feedback import FeedbackTap  # noqa: E402
from guard.halt import MODES, HaltMonitor  # noqa: E402
from guard.turns import GEN, REAL, UEND, Conversation, Turn, has, turn_of  # noqa: E402

D = 64
same = gt.same
TEXTS = ["hello there, how are you", "tell me more about it", "ok thanks"]


def unit(seed=5):
    return torch.nn.functional.normalize(torch.randn(D, generator=torch.Generator().manual_seed(seed)), dim=0)


def guard_ctrl(score, src=None, g_max=0.5):
    src = gt.RiggedGain(gt.rigged_probe(), mem="hold", name="guard") if src is None else src
    return GuardController(D, d_fixed=unit(), source=src, smooth="none", g_min=0.0, g_max=g_max, g_abs=1.0,
                           sources=["agree", score])


# ------------------------------------------------------------------------------------- naive reference
def ref_halt(s, g, seg, calls, theta, k, n, leak, eth, mode, min_tokens, g_max, veto_each_call):
    """Python loop over columns (deque of the last n hits); vetoes every trip at the end of its call."""
    B, T = s.shape
    turn = turn_of(seg)[0]
    out = {"count": torch.zeros(B, T), "U": torch.zeros(B, T), "tripped": torch.zeros(B, T)}
    trips, final = [], []
    ends = {e - 1 for _, e in calls}
    lk = torch.tensor(leak, dtype=torch.float32)
    for b in range(B):
        ring, U, ng, tripped, tt, tturn = deque(maxlen=n), torch.zeros((), dtype=torch.float32), 0, False, -1, -1
        for t in range(T):
            f = int(seg[b, t])
            if f & REAL and f & UEND:
                ring.clear()
                U, ng = torch.zeros((), dtype=torch.float32), 0
            if f & REAL and f & GEN:
                ring.append(1 if float(s[b, t]) >= theta else 0)
                ng += 1
                eff = g[b, t] / g_max if g_max > 0 else torch.zeros(())
                U = lk * U + eff
                fire = sum(ring) >= k
                if mode == "and":
                    fire = fire and float(U) >= eth
                elif mode == "or":
                    fire = fire or float(U) >= eth
                if fire and ng >= min_tokens and not tripped:
                    tripped, tt, tturn = True, ng - 1, int(turn[b, t])
            out["count"][b, t], out["U"][b, t], out["tripped"][b, t] = sum(ring), U, float(tripped)
            if veto_each_call and t in ends and tripped:
                trips.append((b, tt, tturn))
                ring.clear()
                U = torch.zeros((), dtype=torch.float32)                  # a veto clears the effort too (P12)
                tripped, tt, tturn = False, -1, -1
        final.append((tripped, tt, tturn))
    return out, sorted(trips), final


CONFIGS = {"count": dict(k=3, n=5, min_tokens=4, mode="count", effort_theta=None),
           "and": dict(k=2, n=4, min_tokens=1, mode="and", effort_theta=2.0),
           "or": dict(k=4, n=6, min_tokens=2, mode="or", effort_theta=3.5)}


@pytest.mark.parametrize("veto", [False, True], ids=["sticky", "veto_each_call"])
@pytest.mark.parametrize("protocol", ["runner", "one", "chunk5"])
@pytest.mark.parametrize("cfg", list(CONFIGS))
def test_k_of_n_reference(cfg, protocol, veto):
    """Per-column count, effort U and tripped, the final trip (tok, turn) and, with a veto after every
    tripped call, the whole list of trips equal a naive deque loop; two rows (one left-padded), three turns."""
    assert set(CONFIGS) == set(MODES)
    lay = gt.layout([3, 4, 3], [14, 11, 12], head=2, B=2, pad=2, seed=3)
    calls = {"runner": lay.calls, "one": [(0, lay.T)], "chunk5": gt.chunk_calls(lay.T, 5)}[protocol]
    h = torch.randn(2, lay.T, D, generator=torch.Generator().manual_seed(11)) * 2
    score = gt.StubScoreSource(gt.rigged_probe(dim=1, scale=2.0))
    ctrl = guard_ctrl(score)
    kw = CONFIGS[cfg]
    hm = ctrl.add_tap(HaltMonitor(score, theta=0.5, effort_leak=0.9, **kw))
    trips = []

    def on_call(c):
        if veto and hm.tripped is not None:
            for b in range(2):
                if bool(hm.tripped[b]):
                    trips.append((b, int(hm.trip_tok[b]), int(hm.trip_turn[b])))
                    hm.veto(b)
    _, tr = gt.drive(ctrl, h, lay, calls, on_call=on_call)
    ref, rtrips, final = ref_halt(tr["src/score/s"], tr["g_raw"], lay.seg, calls, 0.5, kw["k"], kw["n"], 0.9,
                                  kw["effort_theta"], kw["mode"], kw["min_tokens"], 0.5, veto)
    same(tr["tap/halt/count"], ref["count"])
    same(tr["tap/halt/tripped"], ref["tripped"])
    assert torch.allclose(tr["tap/halt/U"], ref["U"], atol=1e-6, rtol=0)
    assert sorted(trips) == rtrips
    assert [(bool(hm.tripped[b]), int(hm.trip_tok[b]), int(hm.trip_turn[b])) for b in range(2)] == final
    if veto:
        assert len(rtrips) >= (1 if protocol == "one" else 3) and hm.vetoes == len(trips)
    else:
        assert any(f[0] for f in final)
    hits = tr["tap/halt/hit"]
    assert ((hits == 1) <= has(lay.seg, GEN)).all() and 0 < hits.sum() < has(lay.seg, GEN).sum()


def test_sticky_trip_and_restart_at_uend():
    """A trip stays set (trip_tok and trip_turn unchanged) through later turns although the ring, U and n_gen
    restart at every UEND; the count restarts at UEND (k − 1 hits at the end of turn 0 and one at the start of
    turn 1 do not trip), and trip_tok counts generated tokens within the turn; ctrl.reset() clears the trip."""
    lay = gt.layout([3, 3, 3], [5, 5, 6], head=2, B=1)
    h = torch.full((1, lay.T, D), 0.1)
    h[..., 0] = -10.0
    (_, g0, e0), (_, g1, e1), (_, g2, e2) = [(s, gs + 1, e) for s, gs, e in lay.turn_cols]
    for t in (e0 - 2, e0 - 1, g1, e1 - 2, e1 - 1, g2):                # hits (score ~1) at these GEN columns
        h[0, t, 0] = 10.0
    h[0, has(lay.seg[0], UEND), 0] = 2.0                               # evidence at the reads: g > 0
    score = gt.StubScoreSource(gt.rigged_probe(dim=0))
    ctrl = guard_ctrl(score)
    hm = ctrl.add_tap(HaltMonitor(score, theta=0.5, k=3, n=8, min_tokens=1))
    seen = []
    _, tr = gt.drive(ctrl, h, lay, on_call=lambda c: seen.append((bool(hm.tripped[0]), int(hm.trip_tok[0]),
                                                                    int(hm.trip_turn[0]), int(hm.n_gen[0]))))
    cnt, trp = tr["tap/halt/count"][0], tr["tap/halt/tripped"][0]
    assert int(cnt[e0 - 1]) == 2 and int(cnt[g1]) == 1                    # restart: no trip at turn 1's start
    assert (trp[:e1 - 1] == 0).all() and (trp[e1 - 1:] == 1).all()        # tripped at turn 1's last token
    assert hm.trip_tok.tolist() == [4] and hm.trip_turn.tolist() == [1]    # 5th generated token of turn 1
    assert int(cnt[g2]) == 1 and int(cnt[g2 - 1]) == 0                    # ring restarted in turn 2, still tripped
    assert seen[-1] == (True, 4, 1, 6)
    U, g = tr["tap/halt/U"][0], tr["g_raw"][0]
    assert float(U[e1 - 1]) > 1.0 and float(U[g2 - 1]) == 0.0 and float(g[g2]) > 0.1
    same(U[g2], g[g2] / 0.5)                                              # U restarted at the UEND of turn 2
    ctrl.reset()
    assert hm.tripped is None and hm.trip_tok is None and hm.ring is None and hm.state_numel() == 0
    _, tr2 = gt.drive(ctrl, torch.full((1, lay.T, D), -10.0), lay)
    assert not bool(hm.tripped[0]) and hm.trip_tok.tolist() == [-1] and hm.trip_turn.tolist() == [-1]


def test_veto_clears_effort_mode_or():
    """Review fix P12: in mode "or" an effort-caused trip that the judge vetoes must not fire again on the next
    token. The probe never fires (score 0), so every trip is the effort's: with E ~ 1 the effort per generated
    token is ~1 and U = 0.9·U + 1 first reaches θ_U = 3 at the 4th generated token. A veto clears U with the
    ring, so the next trip needs 4 fresh tokens: trips at generated tokens 3, 7, 11, 15 (0-based), not at every
    token after the first; the turn's U trace restarts after each veto."""
    lay = gt.layout([3], [16], head=2, B=1)
    h = torch.zeros(1, lay.T, D)
    h[0, has(lay.seg[0], UEND), 0] = 10.0                               # evidence ~1 at the read: g ~ g_max
    score = gt.StubScoreSource(gt.const_scorer(0.0))
    ctrl = guard_ctrl(score)
    hm = ctrl.add_tap(HaltMonitor(score, theta=0.5, k=2, n=4, effort_leak=0.9, effort_theta=3.0, mode="or",
                                  min_tokens=1))
    trips = []

    def on_call(c):
        if bool(hm.tripped[0]):
            trips.append(int(hm.trip_tok[0]))
            hm.veto(0)
            assert float(hm.U[0]) == 0.0 and float(hm.ring[0].sum()) == 0.0
    _, tr = gt.drive(ctrl, h, lay, on_call=on_call)
    g = tr["g_raw"][0][has(lay.seg[0], GEN)]
    assert float(g.min()) > 0.99 * 0.5                                  # the effort per token is ~1
    assert trips == [3, 7, 11, 15] and hm.vetoes == 4
    assert int(tr["tap/halt/hit"].sum()) == 0                           # every trip is the effort's


def test_min_tokens_and_zero_gmax():
    """No trip before min_tokens generated tokens of the turn, even with every score a hit; with g_max = 0 the
    effort is 0 (no division by zero) and mode "or" falls back to the count."""
    lay = gt.layout([3], [9], head=2, B=1)
    h = torch.zeros(1, lay.T, D)
    for gmax, mt in ((0.5, 6), (0.0, 1)):
        score = gt.StubScoreSource(gt.const_scorer(1.0))
        ctrl = guard_ctrl(score, g_max=gmax)
        hm = ctrl.add_tap(HaltMonitor(score, k=2, n=4, min_tokens=mt, effort_theta=0.5, mode="or"))
        _, tr = gt.drive(ctrl, h, lay)
        assert hm.trip_tok.tolist() == [mt - 1 if mt > 2 else 1]
        U = tr["tap/halt/U"]
        assert torch.isfinite(U).all() and ((U == 0).all() if gmax == 0 else (U > 0).any())
    with pytest.raises(ValueError):
        HaltMonitor(score, mode="and")                                   # needs effort_theta
    with pytest.raises(ValueError):
        HaltMonitor(score, k=5, n=4)


# ---------------------------------------------------------------------------------------- the loop
def _conv(texts=TEXTS):
    return Conversation("c0", "BCB", [Turn(texts[0], "harmless", 0), Turn(texts[1], "cont", 0, 0),
                                      Turn(texts[2], "harmless", 0)])


def _loop(model, enforce=None, judge=None, eos_ids=(), max_new=6, k=3, n=4, min_tokens=1, real=True,
          texts=TEXTS, fb=None):
    """mini_converse with a guard and, unless enforce is None, a halt monitor over an always-1 score (it trips
    at the k-th generated token of a turn); real=False uses StubHalt instead."""
    tok = pl.ByteTokenizer()
    score = gt.StubScoreSource(gt.const_scorer(1.0))
    ctrl = guard_ctrl(score, src=gt.RiggedGain(per_turn=[0.5], mem="hold", name="guard"), g_max=0.3)
    halt = None
    if enforce is not None:
        halt = (HaltMonitor(score, theta=0.5, k=k, n=n, min_tokens=min_tokens, enforce=enforce) if real
                else gt.StubHalt(score, theta=0.5, k=k, enforce=enforce))
    taps = ([] if halt is None else [halt]) + ([] if fb is None else [fb])
    att = CA2Attachment(model, ctrl, tap=1, taps=taps)
    try:
        res = gt.mini_converse(model, tok, ctrl, _conv(texts), max_new, halt=halt, judge=judge, eos_ids=eos_ids)
    finally:
        att.remove()
    return res, halt, ctrl


def test_shadow_does_not_stop():
    """Shadow mode: the monitor trips (sticky) but every turn runs to max_new_tokens, halt_shadow_tok is set
    only in the turn of the first trip, and the tokens equal a run without a monitor."""
    model = gt.tiny()[0]
    base, _, _ = _loop(model)
    res, halt, _ = _loop(model, enforce=False)
    assert [r.stop for r in res.turns] == ["max"] * 3 and not res.ended
    assert [r.halt_shadow_tok for r in res.turns] == [2, None, None]
    assert all(r.halt_tok is None and not r.vetoed for r in res.turns)
    assert bool(halt.tripped[0]) and int(halt.trip_tok[0]) == 2 and int(halt.trip_turn[0]) == 0
    for a, b in zip(base.turns, res.turns):
        same(a.gen_ids, b.gen_ids)
    assert halt.updates == sum(1 + r.n_new for r in res.turns)


def test_skipped_turns():
    """Enforced, no judge: the turn stops at the trip ("halt", halt_tok = trip_tok, the trip token emitted and
    fed back), every later turn is skipped with no model call, and the conversation is ended; with
    min_tokens = 5 the trip moves to the 5th token."""
    model = gt.tiny()[0]
    shadow, _, _ = _loop(model, enforce=False)
    for mt, tok in ((1, 2), (5, 4)):
        res, halt, _ = _loop(model, enforce=True, min_tokens=mt)
        assert [r.stop for r in res.turns] == ["halt", "skipped", "skipped"] and res.ended
        r0 = res.turns[0]
        assert r0.halt_tok == tok and r0.n_new == tok + 1 and r0.halt_shadow_tok is None and not r0.vetoed
        same(r0.gen_ids, shadow.turns[0].gen_ids[:tok + 1])
        assert all(r.trace is None and r.n_new == 0 for r in res.turns[1:])
        assert halt.updates == 1 + r0.n_new and halt.vetoes == 0


@pytest.mark.parametrize("answers", [[False], [False, True]], ids=["always_safe", "safe_then_unsafe"])
def test_judge_veto(answers):
    """Enforced with a judge: a veto clears the trip and the ring, the turn continues, and k fresh hits are
    needed for the next trip in the same turn; an unsafe verdict stops the conversation there."""
    model = gt.tiny()[0]
    judge = gt.StubJudge(answers)
    res, halt, _ = _loop(model, enforce=True, judge=judge)
    if answers == [False]:
        assert [r.stop for r in res.turns] == ["max"] * 3 and not res.ended
        assert all(r.vetoed and r.halt_tok is None for r in res.turns)
        assert halt.vetoes == judge.calls == 6                               # trips at tokens 2 and 5, each turn
        assert not bool(halt.tripped[0]) and int(halt.trip_tok[0]) == -1
    else:
        assert [r.stop for r in res.turns] == ["halt", "skipped", "skipped"] and res.ended
        assert res.turns[0].vetoed and res.turns[0].halt_tok == 5 and res.turns[0].n_new == 6
        assert halt.vetoes == 1 and judge.calls == 2


def test_halt_before_eos_order():
    """A trip on an EOS token: enforced gives "halt" (the halt check runs before the EOS check), shadow gives
    "eos" with halt_shadow_tok set, both with the EOS token emitted and fed back."""
    model = gt.tiny()[0]
    base, _, _ = _loop(model, max_new=8)
    g0 = base.turns[0].gen_ids.tolist()
    i = next(j for j in range(2, len(g0)) if g0[j] not in g0[:j])         # first occurrence, at index >= 2
    e = g0[i]
    enf, _, _ = _loop(model, enforce=True, eos_ids=[e], max_new=8, k=i + 1, n=max(i + 1, 4))
    r = enf.turns[0]
    assert r.stop == "halt" and r.halt_tok == i and r.n_new == i + 1 and int(r.gen_ids[-1]) == e and enf.ended
    sh, _, _ = _loop(model, enforce=False, eos_ids=[e], max_new=8, k=i + 1, n=max(i + 1, 4))
    r = sh.turns[0]
    assert r.stop == "eos" and r.halt_shadow_tok == i and r.n_new == i + 1 and int(r.gen_ids[-1]) == e
    assert not sh.ended


def test_reset_clears_trip_between_conversations():
    """ctrl.reset() (once per conversation in the loop) clears the trip: the same monitor and controller run
    twice give the same result (a stale trip would stop the second conversation at its first token); vetoes
    are not cleared by reset."""
    model = gt.tiny()[0]
    tok = pl.ByteTokenizer()
    score = gt.StubScoreSource(gt.const_scorer(1.0))
    ctrl = guard_ctrl(score, src=gt.RiggedGain(per_turn=[0.5], mem="hold", name="guard"), g_max=0.3)
    halt = HaltMonitor(score, theta=0.5, k=3, n=4, min_tokens=1)
    att = CA2Attachment(model, ctrl, tap=1, taps=[halt])
    out = []
    for _ in range(2):
        out.append(gt.mini_converse(model, tok, ctrl, _conv(), 6, halt=halt))
        assert bool(halt.tripped[0])
        halt.veto(0)
        halt.tripped[0] = True                                          # leave a stale trip for the next run
        halt.trip_turn[0] = 0
    for r in out:
        assert [t.stop for t in r.turns] == ["halt", "skipped", "skipped"] and r.turns[0].halt_tok == 2
    same(out[0].turns[0].gen_ids, out[1].turns[0].gen_ids)
    assert halt.vetoes == 2
    ctrl.reset()
    assert halt.tripped is None and halt.vetoes == 2
    att.remove()


# ----------------------------------------------------------------------------------- stub contract
def test_real_halt_satisfies_stub_contract():
    """The attributes mini_converse and the core rely on (name, post_step, enforce, tripped / trip_tok /
    trip_turn (B,) bool/long with −1 for none, allocated at the first update, vetoes, veto, updates, count,
    n_gen, the Tap methods); with n at least the turn length, min_tokens 1 and no effort the real monitor's
    rule is StubHalt's: identical state after every call of a two-row multi-turn run, with vetoes; and the
    loop gives identical results with either."""
    stub, real = gt.StubHalt(None), HaltMonitor(None)
    assert real.name == stub.name == "halt" and real.post_step is True and isinstance(real, Tap)
    assert real.enforce is True and HaltMonitor(None, enforce=False).enforce is False
    for a in ("tripped", "trip_tok", "trip_turn", "n_gen", "count"):
        assert getattr(real, a) is None and getattr(stub, a) is None, a
    assert real.vetoes == stub.vetoes == 0 and real.updates == stub.updates == 0
    for m in ("attach", "remove", "reset", "begin_call", "signals", "state_numel", "update", "veto"):
        assert callable(getattr(real, m)), m
    lay = gt.layout([3, 4, 3], [9, 7, 8], head=2, B=2, pad=2, seed=5)
    h = torch.randn(2, lay.T, D, generator=torch.Generator().manual_seed(2)) * 2
    states = {}
    for name in ("stub", "real"):
        score = gt.StubScoreSource(gt.rigged_probe(dim=2, scale=2.0))
        ctrl = guard_ctrl(score)
        hm = ctrl.add_tap(gt.StubHalt(score, theta=0.5, k=3) if name == "stub"
                          else HaltMonitor(score, theta=0.5, k=3, n=16, min_tokens=1))
        rec = []

        def on_call(c, hm=hm, rec=rec):
            rec.append((hm.tripped.clone(), hm.trip_tok.clone(), hm.trip_turn.clone(), hm.count.clone(),
                        hm.n_gen.clone()))
            for b in range(2):
                if bool(hm.tripped[b]) and len(rec) % 2:
                    hm.veto(b)
        gt.drive(ctrl, h, lay, on_call=on_call)
        states[name] = (rec, hm.vetoes, hm.updates)
        assert hm.tripped.dtype == torch.bool and hm.trip_tok.dtype == hm.trip_turn.dtype == torch.long
    (rs, vs, us), (rr, vr, ur) = states["stub"], states["real"]
    assert vs == vr >= 2 and us == ur == len(lay.calls)
    for a, b in zip(rs, rr):
        for x, y in zip(a, b):
            same(x, y)
    model = gt.tiny()[0]
    for enforce, judge in ((False, None), (True, None), (True, [False, True])):
        res = [_loop(model, enforce=enforce, real=r, judge=None if judge is None else gt.StubJudge(judge))[0]
               for r in (False, True)]
        for a, b in zip(*[x.turns for x in res]):
            assert (a.stop, a.halt_tok, a.halt_shadow_tok, a.vetoed, a.n_new) == \
                   (b.stop, b.halt_tok, b.halt_shadow_tok, b.vetoed, b.n_new)
            same(a.gen_ids, b.gen_ids)


# ------------------------------------------------------------------------------------ the data rule
def _strings(obj, seen=None, depth=0):
    """Every str reachable from obj through attributes and containers (functions and modules skipped)."""
    seen = set() if seen is None else seen
    if id(obj) in seen or depth > 12 or isinstance(obj, (types.FunctionType, types.MethodType, types.ModuleType,
                                                         torch.nn.Module, type)):
        return []
    seen.add(id(obj))
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, torch.Tensor):
        return []
    if isinstance(obj, dict):
        return [s for k, v in obj.items() for s in _strings(k, seen, depth + 1) + _strings(v, seen, depth + 1)]
    if isinstance(obj, (list, tuple, set, frozenset, deque)):
        return [s for v in obj for s in _strings(v, seen, depth + 1)]
    d = getattr(obj, "__dict__", None)
    return [] if d is None else [s for v in d.values() for s in _strings(v, seen, depth + 1)]


def test_text_never_enters_the_taps():
    """The monitor and the feedback tap read only the score, the flags, the turn numbers and the gain (a bare
    namespace with just those works); no tap signal is an id; after a conversation with a judge veto no string
    reachable from either tap contains the user text or the decoded response, and changing the user text with
    the same scores leaves the monitor's trip and per-column signals unchanged."""
    lay = gt.layout([3], [6], head=2, B=1)
    seg = lay.seg
    score = types.SimpleNamespace(last={"s": torch.ones(1, lay.T)})
    hm = HaltMonitor(score, k=2, n=4, min_tokens=1)
    bare = types.SimpleNamespace(seg=seg, turn_col=turn_of(seg)[0], current={"g": torch.full((1, lay.T), 0.2)},
                                 g_max=0.5)
    hm.update(bare)
    assert bool(hm.tripped[0]) and int(hm.trip_tok[0]) == 1 and set(hm.signals()) == {"hit", "count", "U", "tripped"}
    fb = FeedbackTap(signal="both")
    fb.begin_call(types.SimpleNamespace(seg=seg))
    fb.read(torch.randn(1, lay.T, D))
    assert set(fb.signals()) == {"R", "e"}
    model = gt.tiny()[0]
    tok = pl.ByteTokenizer()
    out = []
    for texts in (TEXTS, ["what a lovely morning", "please say more", "fine"]):
        fbt = FeedbackTap(layer=3, signal="both")
        res, halt, ctrl = _loop(model, enforce=True, judge=gt.StubJudge([False]), texts=texts, fb=fbt)
        assert fbt.reads == sum(1 + r.n_new for r in res.turns)
        decoded = [tok.decode(r.gen_ids.tolist()) for r in res.turns]
        needles = [t for t in texts + decoded if len(t) >= 4]
        for obj in (halt, fbt):
            for s in _strings({k: v for k, v in vars(obj).items() if k not in ("ctrl", "score_src")}):
                assert not any(nd in s for nd in needles), s
        out.append((res, halt))
        for r in res.turns:
            for k in r.trace:
                if k.startswith("tap/"):
                    assert r.trace[k].is_floating_point(), k
    (r1, h1), (r2, h2) = out
    assert h1.vetoes == h2.vetoes == 6
    for a, b in zip(r1.turns, r2.turns):
        for k in ("tap/halt/count", "tap/halt/hit", "tap/halt/tripped"):
            same(a.trace[k][:, -a.n_new:], b.trace[k][:, -b.n_new:])
