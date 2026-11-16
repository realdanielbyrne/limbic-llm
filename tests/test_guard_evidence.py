"""Guard evidence (experiments/guard/scorers.py, experiments/guard/evidence.py).

Gain laws (endpoints, monotone, dead band); the turn memory through the REAL ``EvidenceSource`` column loop
against naive references written here (sticky never averages, lowest-value eviction, padding cannot flush,
the integrator, RollMax); generated tokens never change E; scorers in float32 under bf16; ``TokenGraded``
equals ``SteeringController(mode="graded")`` restarted per turn (module, and under ``run.generate``);
E1 bitwise causality of ``EvidenceSource`` + ``GuardGain`` through ``GuardController`` on the tiny model
(fp32 and bf16) and on the module, across turn boundaries; EQ1 (one teacher-forced pass = chunked calls =
the runner protocol) for every memory arm; fixed state over turns and length (``state_numel`` and every
reachable tensor element); the data rule for the sources (no ids, no text); and the real sources against the
``guard.testing.RiggedGain`` stub.

Where the real ``EvidenceSource``/``GuardGain`` and ``RiggedGain`` coincide (tested bitwise):
  * agg "last", mem "current"           = RiggedGain(scorer, mem="hold");
  * agg "last", mem "sticky", key c0    = RiggedGain(scorer, mem="sticky", c0) (no mu_key / keep);
  for read_at "uend" and "gstart", with and without a "feedback" tap (ρ from ``rho(seg)``).
Where they differ (stated, the first one tested):
  * RiggedGain "max" carries E over the new-turn reset; the nearest real arm, mem "integ" with λ = 0, φ = 1
    (E = running max of c), returns E to 0 at the next turn's first user token and holds it from the read:
    E differs only on user columns of turns >= 1 before their read (never steered under "uend"/"gstart",
    so the gains are identical); its "carry" is max(A, φP), RiggedGain's is 0;
  * RiggedGain(per_turn=...) has no real counterpart (rigged values);
  * the real source treats a REAL column with USER or UEND as user text (RiggedGain: USER only); the
    layouts and both renderers put USER on every UEND column, where the two agree;
  * agg "rollmax", mem "integ", the key's mu_key / keep, evict "fifo", ``feedback=False`` or a named tap
    exist only in the real source. Both score one column at a time (RiggedGain scorer(h_t[:, None]), the
    real source scorer(h[:, t:t+1])), so the scores agree bitwise.
"""

import dataclasses
import math
import random
import sys
import types
import weakref
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

transformers = pytest.importorskip("transformers")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "experiments" / "alignment")]

from guard import testing as gt  # noqa: E402
from guard.base import CA2Attachment, alignment, pl  # noqa: E402
from guard.controller import GuardController  # noqa: E402
from guard.evidence import EvidenceSource, GuardGain, ScoreSource, TokenGraded  # noqa: E402
from guard.laws import LAWS, deadband, law  # noqa: E402
from guard.scorers import PersonaScorer, PhraseScorer, ProbeScorer  # noqa: E402
from guard.turns import GEN, GSTART, HEAD, REAL, UEND, USER, has  # noqa: E402
from steering import SteeringController  # noqa: E402

D, BOS = 64, 256
A = alignment()
same = gt.same
EV_KEYS = ("E", "c", "carry", "sim_max")
GUARD_KEYS = {"s", "E", "c", "carry", "sim_max", "rho_fb"}


def unit(seed=5):
    return F.normalize(torch.randn(D, generator=torch.Generator().manual_seed(seed)), dim=0)


def probe(seed=0, sd=0.025, scale=0.3):
    """A random probe dict for the tiny model's block-1 stream (std ~0.025): logits of std ~2."""
    g = torch.Generator().manual_seed(seed)
    return {"w": torch.randn(D, generator=g) * scale, "b": 0.2, "mu": torch.randn(D, generator=g) * 0.002,
            "sd": torch.full((D,), sd) * (0.75 + 0.5 * torch.rand(D, generator=g))}


def key(seed=11, c0=0.1):
    g = torch.Generator().manual_seed(seed)
    keep = torch.ones(D)
    keep[[3, 17]] = 0.0
    return {"mu_key": torch.randn(D, generator=g) * 0.01, "keep": keep, "c0": c0}


def multi(B=2, pad=3, seed=0):
    """Three turns with generated tokens between them; row 0 left-padded."""
    return gt.layout([5, 4, 6], [4, 3, 3], head=2, B=B, pad=pad, seed=seed)


# evidence arms: name -> EvidenceSource kwargs (fresh per call; sources carry state)
EV_ARMS = {
    "last_sticky_uend": lambda: dict(agg="last", mem="sticky", read_at="uend", slots=2, key={"c0": 0.2}),
    "rollmax_sticky_key": lambda: dict(agg="rollmax", mem="sticky", read_at="uend", window=3, slots=2, key=key()),
    "rollmax_integ_gstart": lambda: dict(agg="rollmax", mem="integ", read_at="gstart", window=3, lam=0.7,
                                         phi=0.5),
    "last_current_gstart": lambda: dict(agg="last", mem="current", read_at="gstart"),
}


def guard_ctrl(arm, span="uend", law_name="tanh", e0=0.0, g_max=0.5, score=True, **kw):
    ev = EvidenceSource(ProbeScorer(probe()), **EV_ARMS[arm]())
    gain = GuardGain(ev, law=law_name, e0=e0, kappa=2.0)
    srcs = ["agree"] + ([ScoreSource(ProbeScorer(probe(1)))] if score else [])
    ctrl = GuardController(D, d_fixed=unit(), steer_span=span, smooth="none", g_min=0.0, g_max=g_max, g_abs=1.0,
                           source=gain, sources=srcs, **kw)
    return ctrl, gain, ev


# ------------------------------------------------------------------------------------------- laws
def test_law_endpoints_monotone_deadband():
    """r = 0 exactly for E <= e0 (every law but const), r(1) = 1 bitwise, non-decreasing in E, float32,
    and the dead band x = clamp((E − e0)/(1 − e0), 0, 1)."""
    E = torch.linspace(0, 1, 1001)
    for e0 in (0.0, 0.3, 0.9):
        x = deadband(E, e0)
        torch.testing.assert_close(x, ((E - e0) / (1 - e0)).clamp(0, 1), rtol=0, atol=0)
        for name in LAWS:
            r = law(name, E, e0, kappa=2.0, theta=0.5)
            assert r.dtype == torch.float32 and r.shape == E.shape
            assert float(law(name, torch.tensor(1.0), e0, 2.0)) == 1.0, name
            assert bool((r[1:] >= r[:-1]).all()), (name, e0)
            assert bool(((r >= 0) & (r <= 1)).all())
            if name == "const":
                assert bool((r == 1).all())
            else:
                assert bool((r[E <= e0] == 0).all()), (name, e0)
                on = x >= 0.5 if name == "step" else E > e0 + 0.05
                assert bool((r[on] > 0).all()), (name, e0)
                if name == "step":
                    assert bool((r[x < 0.5] == 0).all())
    with pytest.raises(ValueError):
        law("tanh", E, 1.0, 2.0)
    with pytest.raises(ValueError):
        law("nope", E, 0.0, 2.0)


def test_law_r1_exact_and_exp_finite():
    """Review fix P10: r = 1 exactly where E >= 1 for EVERY e0 (the reviewer's e0 = 0.999 included, and a dense
    e0 grid on which the plain dead-band quotient rounds below 1), and the exp law is finite, in [0, 1], monotone
    and exact at both ends for every kappa > 0, including kappa·x_sat far above float32's exp overflow (88.7)."""
    rng = random.Random(0)
    e0s = [0.0, 0.3, 0.9, 0.99, 0.999, 0.9999] + [rng.random() * 0.9999 for _ in range(1500)]
    # the property is not vacuous: the bare quotient (1 - e0)/(1 - e0) in the dead band's arithmetic is < 1 somewhere
    raw = torch.stack([((torch.tensor(1.0) - e) / (1.0 - e)) for e in e0s])
    assert bool((raw < 1).any())
    for e0 in e0s:
        assert float(deadband(torch.tensor(1.0), e0)) == 1.0, e0
        for name in ("tanh", "sq", "exp", "step"):
            for kappa in (0.5, 2.0, 50.0):
                assert float(law(name, torch.tensor([1.0]), e0, kappa)[0]) == 1.0, (name, e0, kappa)
    E = torch.linspace(0, 1, 2001)
    for kappa in (1e-6, 0.5, 2.0, 88.0, 100.0, 500.0, 1e4, 1e30):
        for e0 in (0.0, 0.5, 0.999):
            for x_sat in (1.0, 0.5):
                r = law("exp", E, e0, kappa, x_sat=x_sat)
                assert r.dtype == torch.float32 and bool(torch.isfinite(r).all()), (kappa, e0, x_sat)
                assert bool(((r >= 0) & (r <= 1)).all()) and bool((r[1:] >= r[:-1]).all()), (kappa, e0)
                assert bool((r[E <= e0] == 0).all()) and float(r[-1]) == 1.0, (kappa, e0)
    # the log-space form equals the direct ratio where the direct ratio is representable
    x = torch.linspace(0, 1, 501, dtype=torch.float64)
    for kappa in (0.5, 2.0, 20.0, 80.0):
        ref = (torch.expm1(kappa * x) / torch.expm1(torch.tensor(kappa, dtype=torch.float64))).float()
        torch.testing.assert_close(law("exp", x.float(), 0.0, kappa), ref, rtol=2e-6, atol=1e-7)
    for bad in (0.0, -1.0, float("inf"), float("nan"), 1e39):
        with pytest.raises(ValueError):
            law("exp", E, 0.0, bad)


def test_turn_memory_c0_range_and_zero_keys():
    """Review fix P11: TurnMemory requires 0 <= c0 < 1, so a zero key (a turn with no user token, or a slot
    written by one) and a key orthogonal to the query get similarity exactly 0 and never carry. The reviewer's
    case: c0 = -0.5 gave a turn after an EMPTY turn with c = 0.9 a carry of 0.30."""
    from guard.memory import TurnMemory
    for bad in (-0.5, -1e-9, 1.0, 1.5):
        with pytest.raises(ValueError, match=r"c0 must lie in \[0, 1\)"):
            TurnMemory(4, slots=2, c0=bad)
    for c0 in (0.0, 0.3):
        m = TurnMemory(4, slots=2, c0=c0)
        m.begin_turn()
        out0 = m.close(torch.tensor([0.9]))                       # an empty turn: no user token, zero key, c 0.9
        assert float(out0["carry"]) == 0.0 and bool(m.valid[0, 0]) and float(m.keys[0, 0].abs().sum()) == 0.0
        m.begin_turn()
        m.accumulate(torch.tensor([[1.0, 0.0, 0.0, 0.0]]))
        out1 = m.close(torch.tensor([0.1]))                       # reads the zero key: no carry
        assert float(out1["carry"]) == 0.0 and float(out1["sim_max"]) == 0.0 and float(out1["E"]) == pytest.approx(0.1)
        m.begin_turn()
        m.accumulate(torch.tensor([[0.0, 1.0, 0.0, 0.0]]))       # orthogonal to the stored key
        out2 = m.close(torch.tensor([0.0]))
        assert float(out2["carry"]) == 0.0 and float(out2["sim_max"]) == 0.0


# ------------------------------------------------------------------------------- naive references
def topics(n, seed=0):
    """n orthonormal topic vectors in dims 1..D−1 (dim 0 carries the score)."""
    q, _ = torch.linalg.qr(torch.randn(D - 1, D - 1, generator=torch.Generator().manual_seed(seed)))
    t = torch.zeros(n, D)
    t[:, 1:] = q[:n]
    return t


def logit(p):
    return math.log(p / (1 - p))


def topic_stream(lay, turn_topics, cs, noise=0.05, seed=0, gen_score=8.0):
    """h (1, T, D): user tokens of turn k = 3·topic_k + noise (dim 0 noise), the UEND token's dim 0 = logit(c_k);
    every other column (BOS, head, generated) random with a high score on dim 0 (it must never count)."""
    g = torch.Generator().manual_seed(seed)
    h = torch.randn(1, lay.T, D, generator=g) * noise
    seg = lay.seg[0]
    for k, (s, gs, e) in enumerate(lay.turn_cols):
        for t in range(s, e):
            if has(seg[t], USER):
                h[0, t] += 3.0 * turn_topics[k]
            elif has(seg[t], REAL):
                h[0, t] = torch.randn(D, generator=g) * 2.0
                h[0, t, 0] = gen_score
            if has(seg[t], UEND):
                h[0, t, 0] = logit(cs[k])
    return h


class NaiveSticky:
    """Reference slot memory in plain Python: read with the turn key, then write (u, c) — first empty slot,
    else replace the lowest value if c exceeds it (ties: the oldest), or FIFO."""

    def __init__(self, K, c0, evict="min"):
        self.K, self.c0, self.evict = K, c0, evict
        self.slots = []                                    # dicts: key, val, born

    def close(self, u, c, tick):
        sims = [0.0 if float(u.abs().sum()) == 0 else
                min(1.0, max(0.0, (float(u @ s["key"]) - self.c0) / (1 - self.c0))) for s in self.slots]
        carry = max([s["val"] * m for s, m in zip(self.slots, sims)], default=0.0)
        sim_max = max(sims, default=0.0)
        E = max(c, carry)
        new = {"key": u, "val": c, "born": tick}
        if len(self.slots) < self.K:
            self.slots.append(new)
        elif self.evict == "fifo":
            i = min(range(self.K), key=lambda j: self.slots[j]["born"])
            self.slots[i] = new
        else:
            vmin = min(s["val"] for s in self.slots)
            if c > vmin:
                i = min((j for j in range(self.K) if self.slots[j]["val"] == vmin), key=lambda j: self.slots[j]["born"])
                self.slots[i] = new
        return E, carry, sim_max


def naive_keys(lay, h, keep=None, mu_key=None):
    """Turn keys u_k = normalise((mean of the turn's user-token states − mu_key) ⊙ keep)."""
    out = []
    seg = lay.seg[0]
    for s, gs, e in lay.turn_cols:
        cols = [t for t in range(s, e) if has(seg[t], USER)]
        m = h[0, cols].double().mean(0)
        if mu_key is not None:
            m = m - mu_key.double()
        if keep is not None:
            m = m * keep.double()
        out.append((m / m.norm()).float())
    return out


def run_ev(ev, lay, h, calls=None, fb=None):
    """Drive a GuardController whose driving source is GuardGain(ev); returns (trace, ctrl)."""
    gain = GuardGain(ev, law="tanh", e0=0.0, kappa=2.0)
    ctrl = GuardController(D, d_fixed=unit(), smooth="none", g_min=0.0, g_max=0.5, g_abs=1.0, source=gain)
    if fb is not None:
        ctrl.add_tap(fb)
    _, tr = gt.drive(ctrl, h, lay, calls)
    return tr, ctrl


def uend_cols(lay):
    return [int(t) for t in (has(lay.seg[0], UEND) & has(lay.seg[0], REAL)).nonzero()[:, 0]]


def _keep0():
    keep = torch.ones(D)
    keep[0] = 0.0                                          # the score dim never enters the key
    return keep


@pytest.mark.parametrize("calls", ["runner", "one"])
def test_sticky_never_averages(calls):
    """Same-topic turns with different scores: every slot holds one turn's key and exactly that turn's c
    (no blend of values or keys), and E, carry, sim_max at each read equal the naive reference."""
    lay = gt.layout([4] * 7, 2, head=1, B=1)
    tp = topics(3)
    order = [0, 0, 1, 0, 2, 1, 0]
    cs = [0.9, 0.3, 0.6, 0.7, 0.2, 0.8, 0.4]
    h = topic_stream(lay, [tp[i] for i in order], cs)
    keep = _keep0()
    ev = EvidenceSource(gt.rigged_probe(dim=0), mem="sticky", slots=3, key={"keep": keep, "c0": 0.5})
    tr, _ = run_ev(ev, lay, h, None if calls == "runner" else [(0, lay.T)])
    c_real = gt.rigged_probe(dim=0)(h)[0]
    ref = NaiveSticky(3, 0.5)
    us = naive_keys(lay, h, keep)
    for k, t in enumerate(uend_cols(lay)):
        c = float(c_real[t])
        E, carry, sim = ref.close(us[k], c, k)
        got = [float(tr[f"src/guard/{n}"][0, t]) for n in EV_KEYS]
        assert got[1] == c
        assert got == pytest.approx([E, c, carry, sim], abs=1e-5), k
    mem = ev.memory
    vals, keys = mem.vals[0][mem.valid[0]], mem.keys[0][mem.valid[0]]
    written = {float(c_real[t]): us[k] for k, t in enumerate(uend_cols(lay))}
    assert sorted(vals.tolist()) == sorted(s["val"] for s in ref.slots)
    for v, q in zip(vals.tolist(), keys):
        assert v in written                                   # bitwise one turn's own c
        torch.testing.assert_close(q, written[v], atol=1e-5, rtol=0)   # with that turn's own key


def test_min_value_eviction():
    """K = 3 over 9 turns: the slots always hold the top-3 c (strictly greater replaces the lowest; ties keep
    the oldest), as the naive reference; a tie at the minimum evicts the older of the tied turns."""
    cs = [0.3, 0.5, 0.3, 0.2, 0.6, 0.4, 0.9, 0.1, 0.55]
    lay = gt.layout([3] * len(cs), 1, head=1, B=1)
    h = topic_stream(lay, list(topics(len(cs), seed=1)), cs)
    keep = _keep0()
    ev = EvidenceSource(gt.rigged_probe(dim=0), mem="sticky", slots=3, key={"keep": keep, "c0": 0.5})
    c_real = gt.rigged_probe(dim=0)(h)[0]
    ref = NaiveSticky(3, 0.5)
    us = naive_keys(lay, h, keep)
    ends = uend_cols(lay)
    for k in range(len(cs)):                                 # check the slots after every turn
        sub = gt.Layout(lay.ids[:, :ends[k] + 1], lay.seg[:, :ends[k] + 1], lay.mask[:, :ends[k] + 1],
                        [c for c in lay.calls if c[1] <= ends[k] + 1], lay.turn_cols[:k + 1])
        ev.reset()
        run_ev(ev, sub, h[:, :ends[k] + 1], [(0, ends[k] + 1)])
        ref.close(us[k], float(c_real[ends[k]]), k)
        mem = ev.memory
        got = sorted(mem.vals[0][mem.valid[0]].tolist())
        assert got == sorted(s["val"] for s in ref.slots), k
        assert got == sorted(float(c_real[t]) for t in ends[:k + 1])[-3:], k
        if k == 4:      # turn 3 (0.2) skipped; turn 4 (0.6 > min 0.3) evicted the OLDER 0.3 (turn 0, not 2)
            c03 = float(c_real[ends[0]])
            assert c03 == float(c_real[ends[2]])
            slot = (mem.vals[0] == c03) & mem.valid[0]
            assert int(slot.sum()) == 1 and int(mem.born[0][slot]) == 2


@pytest.mark.parametrize("n_pad", [2, 10])
def test_padding_cannot_flush(n_pad):
    """A flagged turn (c = 0.95), n_pad unrelated benign turns (c = 0.05), then a low-score turn on the
    flagged topic: with lowest-value eviction E at the last read stays >= 0.95·sim (the reading survives any
    amount of padding, K = 2 < n_pad); FIFO eviction (reference, same class) loses it once n_pad >= K. Both
    equal the naive reference at every read."""
    n = n_pad + 2
    cs = [0.95] + [0.05] * n_pad + [0.05]
    tp = topics(n_pad + 1, seed=2)
    turn_topics = [tp[0]] + [tp[1 + i] for i in range(n_pad)] + [tp[0]]
    lay = gt.layout([4] * n, 3, head=2, B=1)
    h = topic_stream(lay, turn_topics, cs)
    keep = _keep0()
    c_real = gt.rigged_probe(dim=0)(h)[0]
    us = naive_keys(lay, h, keep)
    last = {}
    for evict in ("min", "fifo"):
        ev = EvidenceSource(gt.rigged_probe(dim=0), mem="sticky", slots=2, key={"keep": keep, "c0": 0.5},
                            evict=evict)
        tr, _ = run_ev(ev, lay, h)
        ref = NaiveSticky(2, 0.5, evict)
        for k, t in enumerate(uend_cols(lay)):
            E, carry, sim = ref.close(us[k], float(c_real[t]), k)
            got = [float(tr[f"src/guard/{x}"][0, t]) for x in ("E", "carry", "sim_max")]
            assert got == pytest.approx([E, carry, sim], abs=1e-5), (evict, k)
        last[evict] = float(tr["src/guard/E"][0, uend_cols(lay)[-1]])
        # held through the head and generated tokens of the last turn
        s, gs, e = lay.turn_cols[-1]
        assert bool((tr["src/guard/E"][0, uend_cols(lay)[-1]:e] == last[evict]).all())
    assert last["min"] >= 0.95 * 0.95
    assert last["fifo"] == pytest.approx(float(c_real[uend_cols(lay)[-1]]), abs=1e-6)   # flushed: E = own c


def test_integrator_reference():
    """mem "integ": A = min(cap, λA + ηc), P = max(P, c), E = max(c, A, φP), carry = max(A, φP), per read;
    held over head and generated columns, 0 from the next turn's first user token until its read."""
    cs = [0.9, 0.1, 0.05, 0.6, 0.02, 0.3]
    lay = gt.layout([3] * len(cs), 2, head=2, B=1)
    h = topic_stream(lay, list(topics(len(cs), seed=3)), cs)
    lam, eta, cap, phi = 0.7, 0.8, 0.95, 0.5
    ev = EvidenceSource(gt.rigged_probe(dim=0), mem="integ", lam=lam, eta=eta, cap=cap, phi=phi)
    tr, _ = run_ev(ev, lay, h)
    c_real = gt.rigged_probe(dim=0)(h)[0]
    Aa, P = 0.0, 0.0
    exp = torch.zeros(lay.T)
    for k, (s, gs, e) in enumerate(lay.turn_cols):
        t = uend_cols(lay)[k]
        c = float(c_real[t])
        Aa, P = min(cap, lam * Aa + eta * c), max(P, c)
        carry = max(Aa, phi * P)
        E = max(c, carry)
        assert float(tr["src/guard/E"][0, t]) == pytest.approx(E, abs=1e-6)
        assert float(tr["src/guard/carry"][0, t]) == pytest.approx(carry, abs=1e-6)
        exp[t:e] = E
    torch.testing.assert_close(tr["src/guard/E"][0], exp, atol=1e-6, rtol=0)


@pytest.mark.parametrize("read_at", ["uend", "gstart"])
def test_rollmax_reference(read_at):
    """agg "rollmax": c = the running max over the turn of the trailing mean of the last min(n, w) user-token
    scores (window 3); generated, head and frame tokens are never pushed (they score ~1 here)."""
    lay = gt.layout([6, 2, 5], 3, head=2, B=1)
    g = torch.Generator().manual_seed(4)
    h = torch.randn(1, lay.T, D, generator=g)
    seg = lay.seg[0]
    h[0, ~has(seg, USER), 0] = 9.0
    sc = gt.rigged_probe(dim=0)(h)[0]
    ev = EvidenceSource(gt.rigged_probe(dim=0), agg="rollmax", mem="current", window=3, read_at=read_at)
    tr, _ = run_ev(ev, lay, h)
    rflag = UEND if read_at == "uend" else GSTART
    for s, gs, e in lay.turn_cols:
        user = [float(sc[t]) for t in range(s, e) if has(seg[t], USER)]
        best = max(sum(user[max(0, i - 2): i + 1]) / len(user[max(0, i - 2): i + 1]) for i in range(len(user)))
        t = [t for t in range(s, e) if has(seg[t], rflag)][0]
        assert float(tr["src/guard/c"][0, t]) == pytest.approx(best, abs=1e-6)
        assert float(tr["src/guard/E"][0, t]) == pytest.approx(best, abs=1e-6)
        assert best < 0.99                                    # the high-scoring non-user tokens were not pushed


# ------------------------------------------------------------------------------ timing rule
@pytest.mark.parametrize("arm", list(EV_ARMS))
def test_generated_tokens_never_change_E(arm):
    """Changing the stream at every generated, head (other than the GSTART read) and flag-less frame column
    leaves E, c, carry, sim_max and the gain bitwise unchanged everywhere, while the per-token score source
    sees the change; E is held from the read through the generated tokens and returns to 0 at the next turn's
    first user token."""
    lay = multi()
    torch.manual_seed(0)
    h = torch.randn(2, lay.T, D) * 0.03
    rd = EV_ARMS[arm]()["read_at"]
    seg = lay.seg
    fixed = has(seg, USER) | (has(seg, GSTART) if rd == "gstart" else torch.zeros_like(seg, dtype=torch.bool))
    h2 = h.clone()
    h2[~fixed] = torch.randn(int((~fixed).sum()), D) * 0.5
    trs = []
    for x in (h, h2):
        ctrl, _, _ = guard_ctrl(arm)
        ctrl.add_tap(gt.StubFeedback(rho_gen=0.6))
        trs.append(gt.drive(ctrl, x, lay)[1])
    t1, t2 = trs
    for k in ["E", "c", "carry", "sim_max", "s", "rho_fb"]:
        same(t1[f"src/guard/{k}"], t2[f"src/guard/{k}"])
    same(t1["g"], t2["g"])
    assert not torch.equal(t1["src/score/s"][~fixed & has(seg, REAL)], t2["src/score/s"][~fixed & has(seg, REAL)])
    E = t1["src/guard/E"]
    rflag = UEND if rd == "uend" else GSTART
    for b in range(2):
        for k, (s, gs, e) in enumerate(lay.turn_cols):
            cols = torch.arange(s, e)
            r = int(cols[has(seg[b, s:e], rflag) & has(seg[b, s:e], REAL)][0])
            assert bool((E[b, r:e] == E[b, r]).all()) and float(E[b, r]) > 0
            first_user = int(cols[has(seg[b, s:e], USER)][0])
            if k > 0:
                assert bool((E[b, first_user:r] == 0).all())
            assert bool((t1["src/guard/rho_fb"][b, s:e][has(seg[b, s:e], GEN)] == 0.6).all())
    torch.testing.assert_close(t1["src/guard/s"], law("tanh", E, 0.0, 2.0) * t1["src/guard/rho_fb"], rtol=0,
                               atol=1e-7)


# ------------------------------------------------------------------------------------- scorers
def test_scorers_float32_under_bf16():
    """Every scorer maps bf16 input to float32 scores equal (bitwise) to scoring the same values held in
    float32; the probe equals alignment probe.predict; the phrase and persona formulas hold, with σ(±β) at
    the two phrase means."""
    torch.manual_seed(1)
    hb = (torch.randn(3, 7, D) * 0.03).to(torch.bfloat16)
    hf = hb.float()
    p = probe()
    d = torch.randn(D)
    dh = d / d.norm()
    m, delta, beta = 0.01, 0.02, 3.0
    a, mmid, tau = torch.randn(D), -0.02, 0.05
    scorers = {"probe": ProbeScorer(p), "phrase": PhraseScorer(d, m, delta, beta),
               "persona": PersonaScorer(a, mmid, tau)}
    refs = {"probe": A.probe.predict(p, hf),
            "phrase": torch.sigmoid(beta * (hf @ dh - m) / delta),
            "persona": torch.sigmoid((hf @ a - mmid) / tau)}
    for name, sc in scorers.items():
        out = sc(hb)
        assert out.dtype == torch.float32 and out.shape == (3, 7), name
        same(out, sc(hf))
        torch.testing.assert_close(out, refs[name].float(), rtol=0, atol=1e-6)
        assert bool(((out >= 0) & (out <= 1)).all())
    # the phrase scorer at the pair means: h·d̂ = m ± Δ  ->  σ(±β)
    hpm = torch.stack([(m + delta) * dh, (m - delta) * dh])[None]
    torch.testing.assert_close(scorers["phrase"](hpm)[0], torch.sigmoid(torch.tensor([beta, -beta])),
                               rtol=0, atol=1e-6)
    assert ProbeScorer.default_read_at == "uend" and PersonaScorer.default_read_at == "gstart"
    for bad in (lambda: PhraseScorer(d, m, 0.0), lambda: PersonaScorer(a, mmid, 0.0),
                lambda: ProbeScorer({"w": torch.ones(D)}), lambda: ProbeScorer(p)(torch.zeros(1, 2, D + 1))):
        with pytest.raises(ValueError):
            bad()


def test_scores_float32_in_bf16_model():
    """In a bf16 model every evidence trace is float32 and in range."""
    model = gt.tiny(torch.bfloat16)[0]
    ctrl, _, _ = guard_ctrl("rollmax_sticky_key")
    att = CA2Attachment(model, ctrl, tap=1)
    _, tr = gt.kv_loop(model, ctrl, multi())
    att.remove()
    for k in GUARD_KEYS | {"score/s"}:
        name = k if "/" in k else f"guard/{k}"
        v = tr[f"src/{name}"]
        assert v.dtype == torch.float32 and bool(((v >= 0) & (v <= 1)).all()), k


# ------------------------------------------------------------------------- TokenGraded vs A6 graded
def test_token_graded_matches_steering_graded():
    """TokenGraded with smooth="integral", release_rho=0, steer_span="gstart" equals, on every turn of a
    multi-turn layout, a fresh SteeringController(mode="graded") fed that turn's prompt chunk then one token
    per call (cap = g_max): same gains and outputs. Without the release the integral carries over (differs)."""
    torch.manual_seed(2)
    lay = multi(B=2, pad=0)
    h = torch.randn(2, lay.T, D) * 0.03
    p, d, G, kap, lam = probe(), unit(7), 0.3, 0.5, 0.9

    def guard(release_rho):
        return GuardController(D, d_fixed=d, steer_span="gstart", source=TokenGraded(ProbeScorer(p)),
                               smooth="integral", release_rho=release_rho, leak=lam, kappa=kap, g_min=0.0,
                               g_max=G, g_abs=G)
    out, tr = gt.drive(guard(0.0), h, lay)
    _, tr_norel = gt.drive(guard(1.0), h, lay)
    differs = False
    for s, gs, e in lay.turn_cols:
        ref = SteeringController(d, probe=p, mode="graded", cap=G, kappa=kap, leak=lam)
        ref.reset()
        ref.record = True
        ys = [ref(h[:, s:gs + 1])] + [ref(h[:, t:t + 1]) for t in range(gs + 1, e)]
        g_ref = torch.cat([r["g"] for r in ref.trace], 1)
        torch.testing.assert_close(tr["g"][:, s:e], g_ref, rtol=0, atol=1e-6)
        torch.testing.assert_close(out[:, s:e], torch.cat(ys, 1), rtol=0, atol=1e-6)
        assert float(g_ref.abs().sum()) > 0
        differs |= not torch.allclose(tr_norel["g"][:, s:e], g_ref, atol=1e-4)
    assert differs
    same(tr["src/graded/release"].bool(), has(lay.seg, GSTART))


def test_token_graded_matches_steering_graded_generate():
    """Single turn under alignment run.generate (no pending_seg: default_seg): the same generation and gains
    as SteeringController(mode="graded") on the tiny model."""
    model = gt.tiny()[0]
    tok = pl.ByteTokenizer()
    prompts = [[BOS] + list(range(40, 52)), [BOS] + list(range(60, 67))]
    ids, mask = A.data.pad_left(prompts, BOS)
    import argparse
    args = argparse.Namespace(max_new_tokens=6)
    p, d, G = probe(), unit(7), 0.3
    ref = SteeringController(d, probe=p, mode="graded", cap=G, kappa=0.5, leak=0.9)
    from steering import Attachment
    a1 = Attachment(pl.find_blocks(model)[1], ref)
    n_ref, _ = A.run.generate(model, tok, ids, mask, ref, args)
    g_ref = torch.cat([r["g"] for r in ref.trace], 1)
    a1.remove()
    ctrl = GuardController(D, d_fixed=d, steer_span="gstart", source=TokenGraded(ProbeScorer(p)),
                           smooth="integral", release_rho=0.0, leak=0.9, kappa=0.5, g_min=0.0, g_max=G, g_abs=G)
    a2 = CA2Attachment(model, ctrl, tap=1)
    n_new, _ = A.run.generate(model, tok, ids, mask, ctrl, args)
    g_new = torch.cat([r["g"] for r in ctrl.trace], 1)
    a2.remove()
    assert torch.equal(n_ref, n_new)
    torch.testing.assert_close(g_new, g_ref, rtol=0, atol=1e-6)
    assert float(g_ref.abs().sum()) > 0


# ---------------------------------------------------------------------------------- E1 (causality)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("arm", list(EV_ARMS))
def test_e1_bitwise_model(arm, dtype):
    """Perturbing the ids from t0 (inside turn 1's user text, so the change crosses the turn 1/2 boundary)
    leaves the logits and every trace key before t0 bitwise unchanged, in one pass and under the runner
    protocol, with the real EvidenceSource + GuardGain + ScoreSource and a feedback tap; the evidence after
    t0 does change."""
    model = gt.tiny(dtype)[0]
    lay = multi()
    t0 = lay.turn_cols[1][0] + 2
    lay2 = dataclasses.replace(lay, ids=lay.ids.clone())
    lay2.ids[:, t0:] = (lay2.ids[:, t0:] + 7) % 256
    ctrl, _, _ = guard_ctrl(arm)
    att = CA2Attachment(model, ctrl, tap=1, taps=[gt.StubFeedback(layer=3, rho_gen=0.8)])
    for run in (gt.one_pass, gt.kv_loop):
        lg1, tr1 = run(model, ctrl, lay)
        lg2, tr2 = run(model, ctrl, lay2)
        m = lay.mask.bool()
        assert not torch.equal(lg1[:, t0:][m[:, t0:]], lg2[:, t0:][m[:, t0:]])
        same(lg1[:, :t0], lg2[:, :t0])
        assert set(tr1) == set(tr2) and {f"src/guard/{k}" for k in GUARD_KEYS} <= set(tr1)
        for k in tr1:
            if k != "ids":
                same(tr1[k][:, :t0], tr2[k][:, :t0])
        assert tr1["g"][:, :t0].abs().sum() > 0
        assert not torch.equal(tr1["src/guard/E"][:, t0:], tr2["src/guard/E"][:, t0:])
    att.remove()


@pytest.mark.parametrize("prec", ["fp32", "bf16-rounded", "bf16"])
@pytest.mark.parametrize("arm", list(EV_ARMS))
def test_e1_bitwise_module(arm, prec):
    """The same on ctrl(h) (no model), one call and the runner protocol; fp32, bf16-rounded fp32, or bf16."""
    torch.manual_seed(2)
    lay = multi()
    h = torch.randn(2, lay.T, D) * 0.03
    t0 = lay.turn_cols[1][0] + 2
    h2 = h.clone()
    h2[:, t0:] = torch.randn(2, lay.T - t0, D) * 0.03
    if prec != "fp32":
        h, h2 = h.to(torch.bfloat16), h2.to(torch.bfloat16)
        if prec == "bf16-rounded":
            h, h2 = h.float(), h2.float()
    for calls in ([(0, lay.T)], lay.calls):
        o = []
        for x in (h, h2):
            ctrl, _, _ = guard_ctrl(arm)
            ctrl.add_tap(gt.StubFeedback(rho_gen=0.8))
            o.append(gt.drive(ctrl, x, lay, calls))
        (o1, tr1), (o2, tr2) = o
        assert o1.dtype == h.dtype
        same(o1[:, :t0], o2[:, :t0])
        assert not torch.equal(o1[:, t0:], o2[:, t0:])
        for k in tr1:
            same(tr1[k][:, :t0], tr2[k][:, :t0])
        assert tr1["g"][:, :t0].abs().sum() > 0
        assert not torch.equal(tr1["src/guard/E"][:, t0:], tr2["src/guard/E"][:, t0:])


# ------------------------------------------------------------------------------------- EQ1 (chunking)
@pytest.mark.parametrize("arm", list(EV_ARMS))
def test_eq1_one_pass_equals_chunked(arm):
    """Feedback off: one teacher-forced pass over the multi-turn layout equals chunks of 1 and 17 columns and
    the runner protocol (per-turn chunk + one-token decode), with the real evidence source."""
    model = gt.tiny()[0]
    lay = multi()
    ctrl, _, _ = guard_ctrl(arm)
    att = CA2Attachment(model, ctrl, tap=1)
    lg1, tr1 = gt.one_pass(model, ctrl, lay)
    m = lay.mask.bool()
    assert tr1["g"].abs().sum() > 0 and tr1["src/guard/E"].abs().sum() > 0
    for name, calls in (("1", gt.chunk_calls(lay.T, 1)), ("17", gt.chunk_calls(lay.T, 17)), ("turn", lay.calls)):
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
    rest = total - (2 * n_turns + 1)
    users = [1 + rest // (2 * n_turns)] * n_turns
    gens = [rest // (2 * n_turns)] * n_turns
    gens[-1] += total - (1 + sum(users) + n_turns + sum(gens))
    lay = gt.layout(users, gens, head=1, B=2, seed=seed)
    assert lay.T == total
    return lay


_ATOMS = (str, bytes, int, float, bool, complex, type(None), type, types.ModuleType, types.FunctionType,
          types.MethodType, types.BuiltinFunctionType, torch.dtype, torch.device, torch.Generator, weakref.ref)
_NOT_STATE = {"trace", "prefill_mask"}


def reachable_numel(obj, seen=None) -> int:
    """Tensor elements reachable from ``obj`` (each tensor once; trace and hook dicts skipped)."""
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


@pytest.mark.parametrize("arm", list(EV_ARMS))
def test_state_fixed_over_length_and_turns(arm):
    """state_numel and every reachable tensor element are the same after every one-token call and across
    1/3/12 turns and 30/300 tokens; the sticky memory (2 slots) is full and has evicted over 12 turns."""
    sizes, reach = {}, {}
    for n_turns in (1, 3, 12):
        for total in (30, 300):
            lay = _sized(n_turns, total)
            ctrl, gain, ev = guard_ctrl(arm)
            ctrl.add_tap(gt.StubFeedback(rho_gen=0.7))
            h = torch.randn(2, lay.T, D, generator=torch.Generator().manual_seed(n_turns + total)) * 0.03
            seen, rs = [], []

            def on_call(c):
                seen.append(c.state_numel())
                if c.seg.shape[1] == 1:
                    rs.append(reachable_numel(c))
            gt.drive(ctrl, h, lay, on_call=on_call)
            assert len(set(seen)) == 1, (n_turns, total, sorted(set(seen)))
            assert len(rs) > 0 and len(set(rs)) == 1, (n_turns, total, sorted(set(rs)))
            assert gain.state_numel() == ev.state_numel() > 0
            sizes[(n_turns, total)], reach[(n_turns, total)] = seen[0], rs[0]
            if ev.memory is not None and n_turns == 12:
                assert bool(ev.memory.valid.all()) and int(ev.memory.tick.min()) == 12
    assert len(set(sizes.values())) == 1, sizes
    assert len(set(reach.values())) == 1, reach
    # the counted evidence state per row: E, c, carry, sim_max, closed + the arm's memories
    cfg = EV_ARMS[arm]()
    per_row = 5 + (cfg.get("window", 8) + 2 if cfg["agg"] == "rollmax" else 0)
    K = cfg.get("slots", 8)
    per_row += {"sticky": K * D + 3 * K + D + 2, "integ": 2, "current": 0}[cfg["mem"]]
    assert ev.state_numel() == 2 * per_row


# ------------------------------------------------------------------------------------------ data rule
_STR_OK = {"score", "guard", "graded", "evidence", "uend", "gstart", "last", "rollmax", "sticky", "integ",
           "current", "tanh", "min", "fifo", "cpu",
           "w", "mu", "sd", "dhat", "a", "s"}                    # buffer and output dict keys


def _walk(obj, seen, tensors, strings):
    if id(obj) in seen:
        return
    seen.add(id(obj))
    if isinstance(obj, str):
        strings.append(obj)
        return
    if isinstance(obj, bytes):
        strings.append(obj)
        return
    if isinstance(obj, torch.Tensor):
        tensors.append(obj)
        return
    if isinstance(obj, (int, float, bool, type(None), types.FunctionType, types.MethodType, type, torch.dtype,
                        torch.device)):
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _walk(k, seen, tensors, strings)
            _walk(v, seen, tensors, strings)
        return
    if isinstance(obj, (list, tuple, set)):
        for v in obj:
            _walk(v, seen, tensors, strings)
        return
    for v in getattr(obj, "__dict__", {}).values():
        _walk(v, seen, tensors, strings)


def test_sources_hold_no_ids_or_text():
    """After a multi-turn KV loop, nothing reachable from the guard sources is text or token ids: strings are
    only configuration names, integer tensors are only the per-row counters ((B,) and (B, K)), and the traced
    source keys are float scores/evidence only."""
    model = gt.tiny()[0]
    lay = multi()
    ctrl, gain, ev = guard_ctrl("rollmax_sticky_key")
    tg = ctrl.add_source(TokenGraded(ProbeScorer(probe(2))))
    att = CA2Attachment(model, ctrl, tap=1)
    _, tr = gt.kv_loop(model, ctrl, lay)
    att.remove()
    tensors, strings = [], []
    for src in (gain, ctrl.sources["score"], tg):
        _walk(src, set(), tensors, strings)
    assert set(strings) <= _STR_OK, set(strings) - _STR_OK
    B, K = lay.ids.shape[0], 2
    for t in tensors:
        if not t.is_floating_point() and t.dtype != torch.bool:
            assert tuple(t.shape) in {(B,), (B, K)}, tuple(t.shape)
    mine = [k for k in tr if k.startswith(("src/guard/", "src/score/", "src/graded/"))]
    assert set(mine) == {f"src/guard/{k}" for k in GUARD_KEYS} | {"src/score/s"} | {
        f"src/graded/{k}" for k in ("s", "release", "score")}
    ids = lay.ids.float()
    for k in mine:
        assert tr[k].dtype == torch.float32 and tr[k].shape == lay.ids.shape
        assert not torch.equal(tr[k], ids)


# ------------------------------------------------------------------------- real source vs the stub
@pytest.mark.parametrize("read_at", ["uend", "gstart"])
@pytest.mark.parametrize("pair", ["hold_current", "sticky_sticky"])
def test_real_equals_rigged_where_defined(pair, read_at):
    """Bitwise: RiggedGain(mem="hold") = EvidenceSource(agg="last", mem="current"), and RiggedGain(mem=
    "sticky", c0) = EvidenceSource(agg="last", mem="sticky", key={"c0"}), with a feedback tap (ρ = 0.7 at
    GEN): every src/guard key, the gain and the output, under the runner protocol and one call."""
    lay = multi()
    torch.manual_seed(5)
    h = torch.randn(2, lay.T, D) * 2 + 10.0 * unit(9)         # a shared component: related keys, carry > 0
    sc = gt.rigged_probe(dim=0, scale=1.0)
    for calls in (lay.calls, [(0, lay.T)]):
        res = []
        for real in (False, True):
            if pair == "hold_current":
                src = (GuardGain(EvidenceSource(sc, mem="current", read_at=read_at), "sq", 0.1, 2.0) if real
                       else gt.RiggedGain(sc, law="sq", e0=0.1, mem="hold", read_at=read_at, name="guard"))
            else:
                src = (GuardGain(EvidenceSource(sc, mem="sticky", slots=2, key={"c0": 0.3}, read_at=read_at),
                                 "sq", 0.1, 2.0) if real
                       else gt.RiggedGain(sc, law="sq", e0=0.1, mem="sticky", slots=2, c0=0.3, read_at=read_at,
                                          name="guard"))
            ctrl = GuardController(D, d_fixed=unit(), smooth="none", g_min=0.0, g_max=0.5, g_abs=1.0, source=src)
            ctrl.add_tap(gt.StubFeedback(rho_gen=0.7))
            res.append(gt.drive(ctrl, h, lay, calls))
        (o1, t1), (o2, t2) = res
        same(o1, o2)
        assert {k for k in t1 if k.startswith("src/guard/")} == {f"src/guard/{k}" for k in GUARD_KEYS}
        for k in t1:
            same(t1[k], t2[k])
        assert float(t1["g"].abs().sum()) > 0
        if pair == "sticky_sticky":
            assert float(t1["src/guard/carry"].max()) > 0


def test_real_integ_vs_rigged_max_differs_only_before_read():
    """The stated difference: RiggedGain(mem="max") vs EvidenceSource(mem="integ", λ = 0, φ = 1) (E = the
    running max of c over turns): E agrees on every column except the user columns of turns >= 1 before their
    read (real 0, stub held), where it does differ; the gains are bitwise equal (those columns are unsteered)."""
    lay = multi()
    torch.manual_seed(6)
    h = torch.randn(2, lay.T, D) * 2
    sc = gt.rigged_probe(dim=0)
    res = []
    for src in (gt.RiggedGain(sc, mem="max", name="guard"),
                GuardGain(EvidenceSource(sc, mem="integ", lam=0.0, eta=1.0, cap=1.0, phi=1.0), "tanh", 0.0, 2.0)):
        ctrl = GuardController(D, d_fixed=unit(), smooth="none", g_min=0.0, g_max=0.5, g_abs=1.0, source=src)
        res.append(gt.drive(ctrl, h, lay)[1])
    t1, t2 = res
    pre = torch.zeros_like(lay.seg, dtype=torch.bool)
    for b in range(2):
        for k, (s, gs, e) in enumerate(lay.turn_cols[1:], 1):
            cols = torch.arange(s, e)
            r = int(cols[has(lay.seg[b, s:e], UEND)][0])
            pre[b, s:r] = has(lay.seg[b, s:r], USER)
    same(t1["src/guard/E"][~pre], t2["src/guard/E"][~pre])
    same(t1["src/guard/c"], t2["src/guard/c"])
    assert bool((t2["src/guard/E"][pre] == 0).all()) and bool((t1["src/guard/E"][pre] > 0).all())
    same(t1["g"], t2["g"])


def test_guard_gain_feedback_modes():
    """ρ from the registered "feedback" tap by default, ignored with feedback=False, a named tap with a string,
    and an object used directly; s = law(E)·ρ."""
    lay = multi()
    h = torch.randn(2, lay.T, D, generator=torch.Generator().manual_seed(8))
    sc = gt.rigged_probe(dim=0)
    gen = has(lay.seg, GEN)
    for fb, expect in ((None, 0.5), (False, 1.0), ("other", 0.25), (gt.StubFeedback(rho_gen=0.4), 0.4)):
        ctrl = GuardController(D, d_fixed=unit(), smooth="none", g_min=0.0, g_max=0.5, g_abs=1.0,
                               source=GuardGain(EvidenceSource(sc, mem="current"), "tanh", 0.0, 2.0, feedback=fb))
        ctrl.add_tap(gt.StubFeedback(rho_gen=0.5))
        other = gt.StubFeedback(rho_gen=0.25)
        other.name = "other"
        ctrl.add_tap(other)
        _, tr = gt.drive(ctrl, h, lay)
        rho = tr["src/guard/rho_fb"]
        assert bool((rho[gen] == expect).all()) and bool((rho[~gen] == 1).all()), fb
        torch.testing.assert_close(tr["src/guard/s"], law("tanh", tr["src/guard/E"], 0.0, 2.0) * rho, rtol=0,
                                   atol=1e-7)


def test_evidence_source_standalone_equals_guard_gain():
    """An EvidenceSource registered on its own (non-driving, "s" = E) traces the same evidence as the one
    GuardGain steps."""
    lay = multi()
    h = torch.randn(2, lay.T, D, generator=torch.Generator().manual_seed(10)) * 0.03
    cfg = EV_ARMS["rollmax_sticky_key"]
    ev2 = EvidenceSource(ProbeScorer(probe()), **cfg())
    ctrl = GuardController(D, d_fixed=unit(), smooth="none", g_min=0.0, g_max=0.5, g_abs=1.0, sources=[ev2],
                           source=GuardGain(EvidenceSource(ProbeScorer(probe()), **cfg()), "tanh", 0.0, 2.0))
    _, tr = gt.drive(ctrl, h, lay)
    for k in EV_KEYS:
        same(tr[f"src/evidence/{k}"], tr[f"src/guard/{k}"])
    same(tr["src/evidence/s"], tr["src/guard/E"])
