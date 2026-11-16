"""Guard feedback damping (experiments/guard/feedback.py): the one-token delay of the damping, the integrator
and ρ against a naive reference (turn reset, floor), EQ2 (the runner protocol equals one call per token, with
the feedback on), the stated open-loop limit of a call covering several generated tokens, the off control and
the n-gram rival (ca2's own regulator), strict causality (bitwise, fp32 and bf16) with the tap on, byte
identity at zero gain with the tap attached, fixed state, and the stub contract (``StubFeedback``) the
evidence source and the loop rely on.

The gain that consumes ρ is ``guard.testing.RiggedGain`` (the stand-in of ``evidence.GuardGain``); model-free
tests feed the tap through ``drive(on_step=...)``.
"""

import dataclasses
import inspect
import math
import sys
import types
import weakref
from pathlib import Path

import pytest
import torch

transformers = pytest.importorskip("transformers")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments")]

from guard import testing as gt  # noqa: E402
from guard.base import CA2Attachment, CA2Controller, ConstantSource, Tap, leaky_scan  # noqa: E402
from guard.controller import GuardController  # noqa: E402
from guard.feedback import FB_ARMS, FeedbackTap, feedback_arm  # noqa: E402
from guard.halt import HaltMonitor  # noqa: E402
from guard.laws import law  # noqa: E402
from guard.turns import GEN, REAL, UEND, has  # noqa: E402

D = 64
same = gt.same
TEXTS = ["hello there, how are you", "tell me more about it", "ok thanks"]
# identity-scale baselines for the tiny random model: z = log‖y‖, e_norm = clamp(log‖y‖ / 10), e_rep = c
BASE = {"ln_mu": 0.0, "ln_sd": 1.0, "fb_mean": torch.zeros(D), "c0": 0.0}


def unit(seed=5):
    return torch.nn.functional.normalize(torch.randn(D, generator=torch.Generator().manual_seed(seed)), dim=0)


def multi(B=2, pad=3, seed=0, gen=(6, 5, 6)):
    return gt.layout([5, 4, 6], list(gen), head=2, B=B, pad=pad, seed=seed)


def guard_ctrl(src=None, g_max=0.5, **kw):
    src = gt.RiggedGain(per_turn=[1.0], law="const", name="guard") if src is None else src
    return GuardController(D, d_fixed=unit(), source=src, smooth="none", g_min=0.0, g_max=g_max, g_abs=1.0, **kw)


def read_hook(c, y):
    c.taps["feedback"].read(y)


def model_arm(gamma=1.0, signal="both", g_max=0.5, halt=False):
    """Guard with a probe-driven RiggedGain (name "guard") consuming the real FeedbackTap on block 3."""
    score = gt.StubScoreSource(gt.rigged_probe())
    ctrl = guard_ctrl(gt.RiggedGain(gt.rigged_probe(), mem="hold", name="guard"), g_max=g_max,
                      sources=["agree", score])
    taps = [FeedbackTap(layer=3, signal=signal, gamma=gamma, base=BASE, z0=0.0, z_cap=10.0)]
    if halt:
        taps.append(HaltMonitor(score, theta=0.5, k=2, n=4, min_tokens=1))
    return ctrl, taps


# ------------------------------------------------------------------------------------- one-token delay
@pytest.mark.parametrize("gamma,leak", [(1.0, 0.9), (2.0, 0.5)])
def test_one_token_delay(gamma, leak):
    """An impulse e in the stream read at generated token t leaves g(t) unchanged and scales g(t+1) by
    exp(−γe), g(t+2) by exp(−γλe), g(t+3) by exp(−γλ²e) (runner protocol: one call per generated token)."""
    lay = gt.layout([4], [8], head=2, B=1)
    t = lay.turn_cols[0][1] + 3                                       # the 3rd generated token
    Y = torch.zeros(1, lay.T, D)
    Y[..., 0] = 0.5                                                   # log‖y‖ < 0: e = 0 off the impulse
    Y[0, t, 0] = math.exp(0.6)                                        # e_norm = 0.6 at t (z0 = 0, z_cap = 1)
    ctrl = guard_ctrl()
    fb = ctrl.add_tap(FeedbackTap(signal="norm", gamma=gamma, leak=leak, rho_min=1e-3, z0=0.0, z_cap=1.0))
    h = torch.randn(1, lay.T, D, generator=torch.Generator().manual_seed(1))
    calls = iter(lay.calls)

    def on_step(c, y):
        s, e = next(calls)
        fb.read(Y[:, s:e])
    _, tr = gt.drive(ctrl, h, lay, on_step=on_step)
    e = tr["tap/feedback/e"][0]
    assert (e[:t] == 0).all() and (e[t + 1:] == 0).all() and abs(float(e[t]) - 0.6) < 1e-5
    g, ev = tr["g_raw"][0], float(e[t])
    gmax = torch.tensor(0.5)
    same(g[t], gmax)                                                  # the impulse does not act on its own token
    same(g[t - 1], gmax)
    for j, f in ((1, ev), (2, leak * ev), (3, leak * leak * ev)):
        assert torch.allclose(g[t + j], gmax * math.exp(-gamma * f), rtol=1e-6, atol=0), j
    same(tr["src/guard/rho_fb"][0, t + 1], torch.exp(torch.tensor(-gamma) * tr["tap/feedback/R"][0, t]))


# ----------------------------------------------------------------- integrator, ρ, turn reset and floor
def _ref_rep(v, gen, ue, lags):
    """Naive turn-local hidden repeat: max over lags of [cos]_+ to GEN columns after the row's last UEND."""
    B, T, _ = v.shape
    out = torch.zeros(B, T)
    for b in range(B):
        last_ue = -1
        for t in range(T):
            if ue[b, t]:
                last_ue = t
            if not gen[b, t]:
                continue
            best = 0.0
            for k in range(1, lags + 1):
                u = t - k
                if u < 0 or u <= last_ue or not gen[b, u]:
                    continue
                c = float(torch.nn.functional.cosine_similarity(v[b, t], v[b, u], dim=0))
                best = max(best, c)
            out[b, t] = best
    return out


def _ref_feedback(Y, seg, signal, gamma, leak, rho_min, lags, base, z0, z_cap):
    """Python reference over the whole stream: e, R per column and ρ under one call per generated token."""
    B, T, _ = Y.shape
    real = has(seg, REAL)
    gen, ue = real & has(seg, GEN), real & has(seg, UEND)
    zn = ((Y.norm(dim=-1).log() - base["ln_mu"]) / base["ln_sd"] - z0) / z_cap
    e_norm = zn.clamp(0, 1)
    e_rep = ((_ref_rep(Y - base["fb_mean"], gen, ue, lags) - base["c0"]) / (1 - base["c0"])).clamp(0, 1)
    e = {"norm": e_norm, "rep": e_rep, "both": torch.maximum(e_norm, e_rep)}[signal] * gen.float()
    R, rho = torch.zeros(B, T), torch.ones(B, T)
    for b in range(B):
        r = 0.0
        for t in range(T):
            if gen[b, t]:
                rho[b, t] = max(math.exp(-gamma * r), rho_min)     # r: carried from the previous call
            r = 0.0 if ue[b, t] else (leak * r + float(e[b, t]) if gen[b, t] else r)
            R[b, t] = r
    return e, R, rho


@pytest.mark.parametrize("signal", ["norm", "rep", "both"])
def test_reset_at_turn_and_floor(signal):
    """Under the runner protocol R, e and ρ equal a naive reference across three turns (two rows, one padded);
    R is 0 at every UEND and ρ = 1 at the first generated token of every turn whatever R was before; ρ sits
    exactly on rho_min where exp(−γR) is below it; ρ = 1 off GEN columns; ctrl.reset() clears the carry."""
    lay = multi()
    torch.manual_seed(7)
    common = torch.randn(D)                                           # shared component: high cosines
    Y = (torch.randn(2, lay.T, D) + 1.5 * common) * (0.2 + torch.rand(2, lay.T, 1)) * 4
    base = {"ln_mu": 1.0, "ln_sd": 0.5, "fb_mean": torch.randn(D) * 0.3, "c0": 0.1}
    kw = dict(signal=signal, gamma=3.0, leak=0.8, rho_min=0.3, lags=3, base=base, z0=1.0, z_cap=3.0)
    ctrl = guard_ctrl()
    fb = ctrl.add_tap(FeedbackTap(**kw))
    calls = iter(lay.calls)

    def on_step(c, y):
        s, e = next(calls)
        fb.read(Y[:, s:e])
    _, tr = gt.drive(ctrl, torch.randn(2, lay.T, D), lay, on_step=on_step)
    e, R, rho = _ref_feedback(Y, lay.seg, **{k: v for k, v in kw.items()})
    assert torch.allclose(tr["tap/feedback/e"], e, atol=1e-5)
    assert torch.allclose(tr["tap/feedback/R"], R, atol=1e-5)
    assert torch.allclose(tr["src/guard/rho_fb"], rho, atol=1e-6)
    gen = has(lay.seg, GEN) & has(lay.seg, REAL)
    ue = has(lay.seg, UEND) & has(lay.seg, REAL)
    assert (tr["tap/feedback/R"][ue] == 0).all()
    for k in range(1, 3):                                             # R was large before the turn began
        first = lay.turn_cols[k][1] + 1
        assert (tr["tap/feedback/R"][:, lay.turn_cols[k - 1][2] - 1] > 0.5).all()
        assert (tr["src/guard/rho_fb"][:, first] == 1).all()
    rf = tr["src/guard/rho_fb"]
    assert (rf[~gen] == 1).all() and (rf >= 0.3).all() and (rf == 0.3).sum() >= 3 and (rf[gen] < 1).any()
    assert fb.R is not None and fb.hrep.ring is not None or signal == "norm"
    ctrl.reset()
    assert fb.R is None and fb.hrep.ring is None and fb.signals() == {}
    same(fb.rho(lay.seg), torch.ones(2, lay.T))


def test_repeat_is_turn_local():
    """The repeat signal compares a generated token only with generated tokens of its own turn: with a frame
    whose user turn is one token (UEND = GSTART) the previous turn's tokens sit within the lags, yet the first
    generated token of every turn reads e = 0 while the later ones of an identical stream read e = 1."""
    lay = gt.layout([1, 1, 1], [4, 4, 4], head=0, B=1)
    ctrl = guard_ctrl()
    fb = ctrl.add_tap(FeedbackTap(signal="rep", lags=4))
    Y = torch.ones(1, lay.T, D)
    calls = iter(lay.calls)

    def on_step(c, y):
        s, e = next(calls)
        fb.read(Y[:, s:e])
    _, tr = gt.drive(ctrl, torch.randn(1, lay.T, D), lay, on_step=on_step)
    e = tr["tap/feedback/e"][0]
    for k, (s, g, end) in enumerate(lay.turn_cols):
        assert float(e[g + 1]) == 0.0, k
        assert torch.allclose(e[g + 2:end], torch.ones(end - g - 2), atol=1e-6), k
        if k:
            assert lay.turn_cols[k - 1][2] - 1 >= g + 1 - 4             # the previous turn is within the lags


# ---------------------------------------------------------------------------------------------- EQ2
def test_eq2_runner_equals_token_by_token():
    """Feedback on (the real tap on block 3, RiggedGain consuming ρ, the halt monitor recording): the runner
    protocol (one chunk per user turn, one call per generated token) equals feeding every column as its own
    call: logits atol 1e-4, every trace key atol 1e-5 (integers exactly); the damping acted."""
    model, tok = gt.tiny()
    lay = gt.chat_layout(tok, TEXTS, gen_lens=[6, 5, 6])
    ctrl, taps = model_arm(halt=True)
    att = CA2Attachment(model, ctrl, tap=1, taps=taps)
    lg1, tr1 = gt.kv_loop(model, ctrl, lay)
    lg2, tr2 = gt.run_calls(model, ctrl, lay, gt.chunk_calls(lay.T, 1))
    att.remove()
    assert torch.allclose(lg1, lg2, atol=1e-4)
    assert set(tr1) == set(tr2) and {"tap/feedback/R", "tap/feedback/e", "src/guard/rho_fb"} <= set(tr1)
    for k, v in tr1.items():
        if v.is_floating_point():
            assert torch.allclose(v, tr2[k], atol=1e-5, equal_nan=True), k
        else:
            assert torch.equal(v, tr2[k]), k
    rho = tr1["src/guard/rho_fb"]
    assert (rho < 0.9).sum() >= 5 and (tr1["g_raw"] > 0).any()


def test_open_loop_within_call():
    """The stated limit: a call covering several generated tokens is open-loop for the damping. Inside it ρ is
    constant at the carried value (max(exp(−γR_prev), ρ_min) of the previous call's last column, 1 after a UEND
    in the call), so it differs from the token-by-token loop; the R trace is unaffected (the reading is
    causal), and strict causality still holds bitwise."""
    lay = multi(B=1, pad=0, gen=(9, 7, 8))
    calls = []
    for s, e in lay.calls:                                            # generated tokens in calls of 3
        if e - s == 1 and calls and calls[-1][1] == s and (calls[-1][1] - calls[-1][0]) < 3 \
                and has(lay.seg[0, calls[-1][0]], GEN):
            calls[-1] = (calls[-1][0], e)
        else:
            calls.append((s, e))
    assert any(e - s == 3 for s, e in calls)
    torch.manual_seed(3)
    h = torch.randn(1, lay.T, D) * 2
    Y = torch.randn(1, lay.T, D) * 4                                  # the stream read: the same in both runs
    runs = {}
    for name, cl in (("token", lay.calls), ("chunk3", calls), ("chunk7", gt.chunk_calls(lay.T, 7))):
        ctrl = guard_ctrl()
        fb = ctrl.add_tap(FeedbackTap(signal="both", gamma=1.0, base=BASE, z0=0.0, z_cap=10.0))
        it = iter(cl)

        def on_step(c, y, fb=fb, it=it):
            s, e = next(it)
            fb.read(Y[:, s:e])
        runs[name] = gt.drive(ctrl, h, lay, cl, on_step=on_step)[1]
    seg = lay.seg[0]
    gen, ue = has(seg, GEN) & has(seg, REAL), has(seg, UEND) & has(seg, REAL)
    n3 = n_fresh = 0
    for name, cl in (("chunk3", calls), ("chunk7", gt.chunk_calls(lay.T, 7))):
        rho, R = runs[name]["src/guard/rho_fb"][0], runs[name]["tap/feedback/R"][0]
        assert torch.allclose(runs["token"]["tap/feedback/R"], runs[name]["tap/feedback/R"], atol=1e-6)
        for s, e in cl:
            carried = max(math.exp(-float(R[s - 1])), 0.25) if s else 1.0
            for t in range(s, e):
                fresh = bool(ue[s:t + 1].any())
                exp = 1.0 if (not gen[t] or fresh) else carried
                assert abs(float(rho[t]) - exp) < 1e-6, (name, s, e, t)
                n_fresh += bool(gen[t] and fresh and carried < 0.9)
            n3 += name == "chunk3" and e - s == 3 and bool(gen[s])
    assert n3 >= 4 and n_fresh >= 1                                  # a new turn inside a call resets ρ to 1
    tok, ch = runs["token"], runs["chunk3"]
    assert (tok["tap/feedback/R"] > 0.2).sum() > 10
    assert not torch.allclose(tok["src/guard/rho_fb"], ch["src/guard/rho_fb"], atol=1e-3)
    # causality under the chunked protocol, bitwise
    t0 = lay.turn_cols[1][1] + 2
    h2 = h.clone()
    h2[:, t0:] = torch.randn(1, lay.T - t0, D)
    outs = []
    for x in (h, h2):
        ctrl = guard_ctrl()
        ctrl.add_tap(FeedbackTap(signal="both", base=BASE, z0=0.0, z_cap=10.0))
        outs.append(gt.drive(ctrl, x, lay, calls, on_step=read_hook))
    (o1, t1), (o2, t2) = outs
    same(o1[:, :t0], o2[:, :t0])
    for k in t1:
        same(t1[k][:, :t0], t2[k][:, :t0])
    assert not torch.equal(o1[:, t0:], o2[:, t0:])


# ------------------------------------------------------------------------------ off control and n-gram rival
def test_damping_off_and_ngram_rival():
    """fb=off (no tap) and a tap with γ = 0 give ρ ≡ 1 and the undamped gain bitwise; fb=ngram is the
    controller's own regulator="ngram": the guard with that arm equals CA2Controller(regulator="ngram") with a
    constant source bitwise (output and gains), and its ρ is exp(−γR) of ca2's n-gram repeat, below 1 where the
    ids repeat."""
    assert FB_ARMS == ("hidden", "norm", "both", "ngram", "off")
    lay = multi(B=2, pad=0)                                           # CA2Controller sees no REAL bits: no padding
    lay.ids[:, 6:] = lay.ids[:, 6:].remainder(3)                      # repeated 4-grams
    h = torch.randn(2, lay.T, D, generator=torch.Generator().manual_seed(9)) * 2
    src = lambda: gt.RiggedGain(gt.rigged_probe(), mem="hold", name="guard")   # noqa: E731
    kw, tap = feedback_arm("off")
    assert kw == {} and tap is None
    ref_o, ref = gt.drive(guard_ctrl(src()), h, lay)
    assert (ref["src/guard/rho_fb"] == 1).all()
    _, t0 = feedback_arm("hidden", gamma=0.0, base=BASE, z0=0.0, z_cap=10.0)
    assert t0.signal == "rep" and feedback_arm("norm")[1].signal == "norm" and feedback_arm("both")[1].signal == "both"
    ctrl = guard_ctrl(src())
    ctrl.add_tap(t0)
    o, tr = gt.drive(ctrl, h, lay, on_step=read_hook)
    assert (tr["src/guard/rho_fb"] == 1).all() and (tr["tap/feedback/e"] > 0).any()
    same(o, ref_o)
    same(tr["g_raw"], ref["g_raw"])
    same(ref["g_raw"], 0.5 * law("tanh", ref["src/guard/E"], 0.0, 2.0) * ref["steer"])
    # the n-gram rival
    kw, tap = feedback_arm("ngram", gamma=1.5, leak=0.7)
    assert tap is None and kw == {"regulator": "ngram", "rep_gamma": 1.5, "rep_leak": 0.7}
    g = GuardController(D, gdir="random", steer_span="all", smooth="none", g_max=0.5, g_abs=1.0, seed=4,
                        source=gt.RiggedGain(per_turn=[1.0], law="const", name="guard"), **kw)
    c = CA2Controller(D, direction="random", steer_from="all", smooth="none", g_max=0.5, g_abs=1.0, seed=4,
                      source=ConstantSource(1.0), **kw)
    og, tg = gt.drive(g, h, lay)
    oc, tc = gt.drive(c, h, lay)
    same(og, oc)
    for k in ("g", "g_raw", "rho", "rep_R", "rep_ngram"):
        same(tg[k], tc[k])
    real = (tc["mask"] > 0) & (tc["idx"] >= 1)
    coef = torch.where(real, torch.full_like(tc["rho"], 0.7), torch.ones_like(tc["rho"]))
    R = leaky_scan(coef, tc["rep_ngram"] * real.float())
    assert torch.allclose(tc["rho"], torch.exp(-1.5 * R), atol=1e-6)
    assert (tc["rho"] < 0.5).any() and (tc["rep_ngram"] > 0).any()


# ---------------------------------------------------------------------------------------- E1, identity
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_e1_bitwise_feedback_on(dtype):
    """Feedback tap on (block 3, signal both) and the halt monitor: perturbing the ids from t0 (inside turn 1)
    leaves the logits and every trace key before t0 bitwise unchanged, in one pass and under the runner
    protocol; the damping acted before t0."""
    model = gt.tiny(dtype)[0]
    lay = multi()
    t0 = lay.turn_cols[1][0] + 2
    lay2 = dataclasses.replace(lay, ids=lay.ids.clone())
    lay2.ids[:, t0:] = (lay2.ids[:, t0:] + 7) % 256
    ctrl, taps = model_arm(halt=True)
    att = CA2Attachment(model, ctrl, tap=1, taps=taps)
    for run in (gt.one_pass, gt.kv_loop):
        lg1, tr1 = run(model, ctrl, lay)
        lg2, tr2 = run(model, ctrl, lay2)
        m = lay.mask.bool()
        assert not torch.equal(lg1[:, t0:][m[:, t0:]], lg2[:, t0:][m[:, t0:]])
        same(lg1[:, :t0], lg2[:, :t0])
        assert set(tr1) == set(tr2) and "tap/feedback/R" in tr1 and "tap/halt/U" in tr1
        for k in tr1:
            if k != "ids":
                same(tr1[k][:, :t0], tr2[k][:, :t0])
        assert tr1["g"][:, :t0].abs().sum() > 0 and (tr1["tap/feedback/R"][:, :t0] > 0).any()
        if run is gt.kv_loop:
            assert (tr1["src/guard/rho_fb"][:, :t0] < 1).any()
    att.remove()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_zero_gain_tap_attached_byte_identical(dtype):
    """With the real feedback tap and halt monitor attached, the `none` arm (g_max = 0) and a zero-evidence
    arm give the base model's logits byte for byte over the multi-turn KV loop, while the tap integrates."""
    model = gt.tiny(dtype)[0]
    lay = multi()
    base, _ = gt.kv_loop(model, None, lay)
    for name, g_max, src in (("none", 0.0, gt.RiggedGain(gt.rigged_probe(), mem="hold", name="guard")),
                             ("zero_evidence", 0.5, gt.RiggedGain(per_turn=[0.0], mem="max", name="guard"))):
        score = gt.StubScoreSource(gt.rigged_probe())
        ctrl = guard_ctrl(src, g_max=g_max, sources=["agree", score])
        taps = [FeedbackTap(layer=3, signal="both", base=BASE, z0=0.0, z_cap=10.0),
                HaltMonitor(score, k=2, n=4, min_tokens=1, effort_theta=0.5, mode="or")]
        att = CA2Attachment(model, ctrl, tap=1, taps=taps)
        lg, tr = gt.kv_loop(model, ctrl, lay)
        att.remove()
        assert torch.equal(lg, base), name
        assert (tr["g"] == 0).all() and (tr["tap/feedback/R"] > 0).any(), name
        assert torch.isfinite(tr["tap/halt/U"]).all() and (tr["tap/halt/U"] == 0).all(), name
    again, _ = gt.kv_loop(model, None, lay)
    assert torch.equal(again, base)


# ---------------------------------------------------------------------------------------- fixed state
_ATOMS = (str, bytes, int, float, bool, complex, type(None), type, types.ModuleType, types.FunctionType,
          types.MethodType, types.BuiltinFunctionType, torch.dtype, torch.device, torch.Generator, weakref.ref)


def reachable_numel(obj, seen=None) -> int:
    """Tensor elements reachable from obj (as tests/test_guard_core.py), trace and hook dicts excluded."""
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
    return sum(reachable_numel(v, seen) for k, v in d.items()
               if k not in {"trace", "prefill_mask"} and "hook" not in k)


def test_fixed_state():
    """With the feedback tap (signal both) and the halt monitor, state_numel and every reachable tensor element
    are the same after every one-token call, over 1/3/12 turns and 30/300 columns; the taps' own counts are
    R + ring (B(1 + lags·D + lags)) and B(n + 5)."""
    sizes, reach = set(), set()
    for n_turns in (1, 3, 12):
        for total in (30, 300):
            rest = total - (2 * n_turns + 1)
            users = [1 + rest // (2 * n_turns)] * n_turns
            gens = [rest // (2 * n_turns)] * n_turns
            gens[-1] += total - (1 + sum(users) + n_turns + sum(gens))
            lay = gt.layout(users, gens, head=1, B=2)
            assert lay.T == total
            score = gt.StubScoreSource(gt.rigged_probe())
            ctrl = guard_ctrl(gt.RiggedGain(gt.rigged_probe(), name="guard"), sources=["agree", score])
            fb = ctrl.add_tap(FeedbackTap(signal="both", lags=5, base=BASE))
            hm = ctrl.add_tap(HaltMonitor(score, k=2, n=6, min_tokens=1))
            h = torch.randn(2, lay.T, D, generator=torch.Generator().manual_seed(total + n_turns))
            seen, rs = [], []

            def on_call(c):
                seen.append(c.state_numel())
                if c.seg.shape[1] == 1:
                    rs.append(reachable_numel(c))
            gt.drive(ctrl, h, lay, on_call=on_call, on_step=read_hook)
            assert len(set(seen)) == 1 and len(set(rs)) == 1, (n_turns, total)
            assert fb.state_numel() == 2 * (1 + 5 * D + 5) and hm.state_numel() == 2 * (6 + 5)
            sizes.add(seen[0])
            reach.add(rs[0])
    assert len(sizes) == 1 and len(reach) == 1


# ------------------------------------------------------------------------------------- stub contract
def test_real_feedback_satisfies_stub_contract():
    """Every attribute and behaviour of StubFeedback that RiggedGain / GuardGain and the loops rely on: name,
    post_step False, a ca2 Tap, attach on a block in [inject_before, n) (else ValueError) through a hook that
    returns None, read(y) counted, rho(seg) float32 (B, T) on seg's device with 1 off GEN columns, signals
    R and e only after a read, reset/remove; text and ids never enter it (read needs only ctrl.seg)."""
    stub, real = gt.StubFeedback(layer=3), FeedbackTap(layer=3)
    assert real.name == stub.name == "feedback" and real.post_step is False and isinstance(real, Tap)
    for m in ("attach", "remove", "reset", "begin_call", "signals", "state_numel", "read", "rho"):
        assert callable(getattr(real, m)), m
    assert list(inspect.signature(real.read).parameters) == ["y"]
    assert list(inspect.signature(real.rho).parameters) == ["seg"]
    model = gt.tiny()[0]
    for bad in (1, 4):                                                # below the injection site, past the last block
        with pytest.raises(ValueError):
            FeedbackTap(layer=bad).attach(types.SimpleNamespace(ctrl=None, blocks=model.model.layers,
                                                                inject_before=2))
    att = CA2Attachment(model, guard_ctrl(), tap=1, taps=[real])
    assert len(real.handles) == 1
    lay = multi(B=1, pad=0)
    _, tr = gt.kv_loop(model, att.ctrl, lay)
    assert real.reads == len(lay.calls) and set(k for k in tr if k.startswith("tap/feedback/")) == {
        "tap/feedback/R", "tap/feedback/e"}
    att.remove()
    assert real.handles == [] and "feedback" not in att.ctrl.taps
    seg = lay.seg
    r = real.rho(seg)
    assert r.dtype == torch.float32 and r.shape == seg.shape and r.device == seg.device
    assert (r[~has(seg, GEN)] == 1).all()
    # read uses nothing of the controller but the flags of this call
    fb = FeedbackTap(signal="both", base=BASE)
    fb.begin_call(types.SimpleNamespace(seg=lay.seg[:, :5]))
    assert fb.signals() == {}
    fb.read(torch.randn(1, 5, D))
    assert set(fb.signals()) == {"R", "e"}
    with pytest.raises(ValueError):
        fb.read(torch.randn(1, 4, D))                                 # flags of another shape: refused
