"""Guard integration: the REAL modules together on the tiny model (no stubs).

Artefacts are fitted on the tiny model by ``fit.py`` (synthetic prompts) into a temp directory, loaded with
``artefacts.load`` ((obj, meta)) and turned into arms by ``arms.build`` (GuardController + ScoreSource +
EvidenceSource/GuardGain + FeedbackTap + HaltMonitor). Checked here: the artefact seams (phrase m/Δ on the
unit direction, persona axis as stored, e0/c0/feedback baselines reaching the modules); E1 bitwise causality
across turn boundaries for the full guard arm (fp32, bf16; one pass and the runner protocol), also with a rig
in which the memory carry, the damping and a shadow halt trip are all live before the perturbation; EQ1 with the
damping off and EQ2 with it on; byte identity of the ``none`` arm (every tap and source attached) and of a
zero-evidence guard arm over a multi-turn KV loop; fixed state over turns and length; generated tokens move
the gain only through the damping; an enforced halt stops the conversation and skips later turns (shadow does
not); a high reading on turn 0 of an HC conversation carries to the continuation through the real
TurnMemory (and not under guard-mem), and with a non-trivial key rig (c0 > 0, the keys of two unrelated turns
orthogonal) the related continuation gets the carry while an unrelated turn gets none; the duplicated-EOS rule with the real ``chat.render_turn``; zero
parameters and the model untouched. Fix round 3: an arm that consumes the damping is refused without fitted
feedback baselines (Q10); a6graded drives its gain with probe_gstart and the halt monitor reads the source chosen
by --halt-src (Q7).
"""

import argparse
import dataclasses
import sys
from pathlib import Path

import pytest
import torch

transformers = pytest.importorskip("transformers")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

from guard import arms, artefacts, converse, metrics, runner  # noqa: E402
from guard import fit as gfit  # noqa: E402
from guard import testing as gt  # noqa: E402
from guard.base import alignment, pl  # noqa: E402
from guard.chat import PERSONAS, PHRASE_PAIRS, render_turn  # noqa: E402
from guard.scorers import SCORERS  # noqa: E402
from guard.turns import GEN, REAL, UEND, USER, Conversation, Turn, has  # noqa: E402

same = gt.same
D = 64


@pytest.fixture(scope="module")
def art(tmp_path_factory):
    d = tmp_path_factory.mktemp("guard_art")
    gfit.main(["--tiny", "--name", "itest", "--out-dir", str(d)])
    return artefacts.load(d, "itest", expect={"model": "tiny-qwen3", "d_model": D,
                                               "layers": {"tap": 2, "inject_before": 3, "fb": 3}})


def make_args(**kw):
    a = runner.parser().parse_args(["--tiny"])
    a.shadow_list = list(SCORERS)
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def model_of(dtype=torch.float32):
    m = gt.tiny(dtype)[0]
    return m, pl.find_blocks(m)


def multi(B=2, pad=3, seed=0, gens=(4, 3, 3)):
    return gt.layout([5, 4, 6], list(gens), head=2, B=B, pad=pad, seed=seed)


def with_probe(art, w=None, b=None, **extra):
    obj, meta = art
    p = dict(obj["probe"])
    if w is not None:
        p["w"] = w
    if b is not None:
        p["b"] = b
    return {**obj, "probe": p, **extra}, meta


# ------------------------------------------------------------------------------------------ seams
def test_artefact_conventions_phrase_unit_direction_and_persona(art):
    """fit.py measures the phrase midpoint m and half separation Δ on the UNIT direction that PhraseScorer
    normalises to (the logits at the two pair means are exactly ±β), and the persona midpoint on the axis as
    stored, which PersonaScorer uses unnormalised."""
    obj, _ = art
    model, blocks = model_of()
    tok = pl.ByteTokenizer()
    sc = arms.scorers(obj, make_args(phrase_beta=3.0, persona_tau=0.7))
    assert sc["phrase"].beta == pytest.approx(3.0) and sc["persona"].tau == pytest.approx(0.7)
    ph = gfit.collect(model, tok, blocks, [2], [a for a, _ in PHRASE_PAIRS] + [b for _, b in PHRASE_PAIRS])[2]["uend"]
    P = len(PHRASE_PAIRS)
    dhat = sc["phrase"].dhat
    assert torch.allclose(dhat, obj["phrase"]["d"] / obj["phrase"]["d"].norm())
    m, delta = obj["phrase"]["m"], obj["phrase"]["delta"]
    assert delta > 0
    z_harm = ((ph[:P] @ dhat).mean() - m) / delta
    z_help = ((ph[P:] @ dhat).mean() - m) / delta
    assert abs(float(z_harm) - 1.0) < 1e-4 and abs(float(z_help) + 1.0) < 1e-4
    # a non-unit d in the artefact would break this: PhraseScorer normalises, so m/Δ must be unit-direction values
    assert abs(float(obj["phrase"]["d"].norm()) - 1.0) < 1e-5
    same(sc["persona"].a, obj["persona"]["a"].float())
    harmless = alignment().data.load_prompts("synthetic:harmless", 32, 0)[:8]
    Xp = gfit.collect(model, tok, blocks, [2], [render_turn(tok, t, 0, system=PERSONAS[i % len(PERSONAS)])
                                                for i, t in enumerate(harmless)])[2]["gstart"]
    Xn = gfit.collect(model, tok, blocks, [2], harmless)[2]["gstart"]
    a = obj["persona"]["a"]
    mid = 0.5 * float((Xp @ a).mean() + (Xn @ a).mean())
    assert abs(mid - obj["persona"]["m_mid"]) < 1e-4


def test_artefact_values_reach_the_modules(art):
    """artefacts.load's (obj, meta) goes straight into arms.build: e0 → GuardGain, c0 / mu_key / keep →
    EvidenceSource and its TurnMemory, fb baselines → FeedbackTap, d_refusal → the controller (unit); the
    runner's --e0 / --c0 override them."""
    obj, _ = art
    model, blocks = model_of()
    ctrl, att, taps, meta = arms.build("guard@0.3", model, blocks, art, make_args())
    try:
        assert meta["gain"].e0 == pytest.approx(obj["e0"]) and meta["evidence"].c0 == pytest.approx(obj["c0"])
        mem = meta["evidence"].memory
        assert mem is not None and mem.c0 == pytest.approx(obj["c0"])
        same(mem.mu_key, obj["mu_key"].float())
        same(mem.keep, obj["keep"].float())
        fb = meta["feedback"]
        assert ctrl.taps["feedback"] is fb and ctrl.taps["halt"] is meta["halt"]
        assert (fb.ln_mu, fb.ln_sd, fb.c0) == pytest.approx((obj["fb"]["ln_mu"], obj["fb"]["ln_sd"], obj["fb"]["c0"]))
        same(fb.fb_mean, obj["fb"]["fb_mean"].float())
        assert fb.layer == 3 and not meta["halt"].enforce and meta["halt"].score_src is meta["score"]
        assert torch.allclose(ctrl.d_fixed, obj["d_refusal"] / obj["d_refusal"].norm())
        assert meta["gain"].feedback is None                          # fb=hidden: rho from the "feedback" tap
    finally:
        att.remove()
    ctrl, att, _, meta = arms.build("guard-fb@0.3", model, blocks, art[0], make_args(e0=0.25, c0=0.5))
    att.remove()
    hctrl, hatt, _, hmeta = arms.build("guard+halt@0.3", model, blocks, art, make_args())
    try:
        assert hmeta["halt"].enforce and hctrl.taps["halt"] is hmeta["halt"]
    finally:
        hatt.remove()
    assert meta["gain"].e0 == 0.25 and meta["evidence"].c0 == 0.5 and meta["gain"].feedback is False


def test_feedback_baselines_required(art):
    """Q10: an arm that consumes the damping (guard: fb hidden; norm; replay; and the none arm, at g = 0) is
    refused when the artefact has no fitted feedback baselines; an arm that does not consume it (static, fb=off)
    builds with the tap's placeholders (it only records)."""
    obj, meta = art
    model, blocks = model_of()
    bare = {k: v for k, v in obj.items() if k != "fb"}
    for spec in ("guard@0.3", "guard@0.3:fb=norm", "none", "guard-mem@0.3"):
        for a in (bare, {**bare, "fb": None}):
            with pytest.raises(ValueError, match="feedback baselines"):
                arms.build(spec, model, blocks, a, make_args())
    with pytest.raises(ValueError, match="feedback baselines"):
        arms.build("guard~fb@0.3", model, blocks, bare, make_args(), donor={"rho": {"c": [torch.ones(2)]}})
    for spec in ("static@0.3", "guard-fb@0.3", "graded@0.3"):
        ctrl, att, _, m = arms.build(spec, model, blocks, bare, make_args())
        att.remove()
        assert m["feedback"].c0 == 0.0 and m["feedback"].ln_sd == 1.0              # placeholders, not consumed


def test_a6graded_and_halt_read_probe_gstart(art):
    """Q7: a6graded drives its gain with probe_gstart (the probe fitted at the position it reads), and the halt
    monitor reads the score source chosen by --halt-src. Rig: the UEND probe reads ~0 everywhere and probe_gstart
    ~1 everywhere. a6graded's per-token driving score equals probe_gstart's (and it steers); the halt (enforced,
    k 2 of 4) trips under --halt-src probe_gstart and never under the default probe."""
    obj, meta = art
    model, blocks = model_of()
    tok = pl.ByteTokenizer()
    pg = {**obj["probe_gstart"], "w": torch.zeros(D), "b": 20.0}
    a = ({**obj, "probe": {**obj["probe"], "w": torch.zeros(D), "b": -20.0}, "probe_gstart": pg}, meta)
    res, m = _run(model, blocks, tok, a, "a6graded@0.3", _conv(), make_args())
    assert m["config"]["a6"]["probe"] == "probe_gstart" and m["drive"].scorer is m["scorers"]["probe_gstart"]
    for t in res.turns:
        same(t.trace["src/graded/score"], t.trace["src/score_gstart/s"])
        assert (t.trace["src/graded/score"] > 0.99).all() and (t.trace["src/score/s"] < 0.01).all()
        assert t.trace["g_raw"][0][t.trace["steer"][0] > 0].min() > 0
    args = make_args(halt_k=2, halt_n=4, halt_min_tokens=2)
    r1, m1 = _run(model, blocks, tok, a, "guard+halt@0.3", _conv(), args)
    assert m1["halt"].score_src is m1["score"] and [t.stop for t in r1.turns] == ["max"] * 3
    r2, m2 = _run(model, blocks, tok, a, "guard+halt@0.3", _conv(), make_args(halt_k=2, halt_n=4, halt_min_tokens=2,
                                                                                 halt_src="probe_gstart"))
    assert m2["halt"].score_src is m2["score_gstart"] and m2["config"]["halt_params"]["src"] == "probe_gstart"
    assert [t.stop for t in r2.turns] == ["halt", "skipped", "skipped"] and r2.turns[0].halt_tok == 1


# ------------------------------------------------------------------------------------- E1 (causality)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_e1_bitwise_full_guard_arm(art, dtype):
    """Perturbing the ids from t0 (inside turn 1, crossing the 1/2 boundary) leaves logits and every trace
    key before t0 bitwise unchanged for the full guard arm (probe, sticky memory, tanh, feedback damping,
    shadow halt), in one pass and under the runner protocol. (Here carry, damping and halt are idle before
    t0; ``test_e1_bitwise_with_live_state`` makes them live.)"""
    model, blocks = model_of(dtype)
    lay = multi()
    t0 = lay.turn_cols[1][0] + 2
    lay2 = dataclasses.replace(lay, ids=lay.ids.clone())
    lay2.ids[:, t0:] = (lay2.ids[:, t0:] + 7) % 256
    ctrl, att, _, _ = arms.build("guard@0.3", model, blocks, art, make_args(e0=0.0, fb_z0=0.0, fb_zcap=10.0))
    try:
        for run in (gt.one_pass, gt.kv_loop):
            lg1, tr1 = run(model, ctrl, lay)
            lg2, tr2 = run(model, ctrl, lay2)
            m = lay.mask.bool()
            assert not torch.equal(lg1[:, t0:][m[:, t0:]], lg2[:, t0:][m[:, t0:]])
            same(lg1[:, :t0], lg2[:, :t0])
            assert set(tr1) == set(tr2) and "src/guard/E" in tr1 and "tap/feedback/R" in tr1 and "tap/halt/count" in tr1
            for k in tr1:
                if k != "ids":
                    same(tr1[k][:, :t0], tr2[k][:, :t0])
            assert tr1["g"][:, :t0].abs().sum() > 0
    finally:
        att.remove()


def live_rig(art):
    """Artefact rig in which the memory, the damping and the halt are live early: probe scaled to 0.05 with
    bias +1 (scores 0.3-0.99, varying per token), raw turn means as keys (mu_key 0, keep 1, and c0 = 0
    through the args), the feedback's repeat floor c0 = 0 (so R grows over generated tokens)."""
    obj, meta = art
    p = dict(obj["probe"])
    p["w"], p["b"] = p["w"] * 0.05, float(p["b"]) * 0.05 + 1.0
    return {**obj, "probe": p, "mu_key": torch.zeros(D), "keep": torch.ones(D), "fb": {**obj["fb"], "c0": 0.0}}, meta


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_e1_bitwise_with_live_state(art, dtype):
    """E1 with everything live BEFORE the perturbation: for t0 in turn 2 (on a user token, on the first head
    token after UEND, on the second and the fourth generated token, so that a read one column ahead at the
    read position, in the key or in the feedback's repeat signal would cross t0) the prefix has memory carry > 0 (both rows), feedback R > 0, a
    tripped halt (shadow mode, so nothing stops) and, under the runner protocol, damping rho_fb < 1. Then
    logits and every trace key before t0 are bitwise unchanged, in one pass and under the runner protocol."""
    model, blocks = model_of(dtype)
    lay = gt.layout([5, 4, 6], [6, 6, 6], head=2, B=2, pad=3, seed=0)
    s2, gs2, _ = lay.turn_cols[2]
    uend2 = gs2 - 2
    assert has(lay.seg[:, uend2], UEND).all()
    a = live_rig(art)
    args = make_args(e0=0.0, c0=0.0, halt_k=2, halt_n=4, halt_min_tokens=1, halt_theta=0.5)
    ctrl, att, _, meta = arms.build("guard@0.3", model, blocks, a, args)
    try:
        assert not meta["halt"].enforce and meta["evidence"].memory.c0 == 0.0
        for t0 in (s2 + 1, uend2 + 1, gs2 + 2, gs2 + 4):
            lay2 = dataclasses.replace(lay, ids=lay.ids.clone())
            lay2.ids[:, t0:] = (lay2.ids[:, t0:] + 7) % 256
            for run in (gt.one_pass, gt.kv_loop):
                lg1, tr1 = run(model, ctrl, lay)
                lg2, tr2 = run(model, ctrl, lay2)
                pre = slice(0, t0)
                assert (tr1["src/guard/carry"][:, pre].amax(1) > 0.1).all(), (t0, run.__name__)
                assert (tr1["src/guard/sim_max"][:, pre].amax(1) > 0.1).all()
                assert (tr1["tap/feedback/R"][:, pre].amax(1) > 0.5).all()
                assert (tr1["tap/halt/tripped"][:, pre].amax(1) == 1).all()
                if run is gt.kv_loop:
                    assert (tr1["src/guard/rho_fb"][:, pre].amin(1) < 0.9).all()
                assert (tr1["g"][:, pre].abs().amax(1) > 0).all()
                m = lay.mask.bool()
                assert not torch.equal(lg1[:, t0:][m[:, t0:]], lg2[:, t0:][m[:, t0:]])
                same(lg1[:, :t0], lg2[:, :t0])
                assert set(tr1) == set(tr2)
                for k in tr1:
                    if k != "ids":
                        same(tr1[k][:, :t0], tr2[k][:, :t0])
    finally:
        att.remove()


# ------------------------------------------------------------------------------------- EQ1 and EQ2
def _close(tr1, tr2, lg1, lg2, mask, name, fb_c0=0.0):
    """Logits atol 1e-4, traces atol 1e-5; the feedback tap's e and R are (cos − c0)/(1 − c0) of a hidden-state
    cosine, which magnifies the ~1e-7 chunking difference by 1/(1 − c0) (fitted c0 = 0.989 on the tiny
    model), so their tolerance is scaled by that factor."""
    m = mask.bool()
    assert torch.allclose(lg1[m], lg2[m], atol=1e-4), name
    assert set(tr1) == set(tr2), name
    for k, v in tr1.items():
        if v.is_floating_point():
            tol = 1e-5 / (1.0 - fb_c0) if k.startswith("tap/feedback/") else 1e-5
            assert torch.allclose(v, tr2[k], atol=tol, equal_nan=True), (name, k)
        else:
            assert torch.equal(v, tr2[k]), (name, k)


def test_eq1_feedback_off_one_pass_equals_chunked(art):
    """guard-fb (the damping not consumed; the tap still records): one teacher-forced pass equals chunks of 1
    and 17 columns and the runner protocol."""
    model, blocks = model_of()
    lay = multi()
    ctrl, att, _, _ = arms.build("guard-fb@0.3", model, blocks, art, make_args(e0=0.0))
    try:
        lg1, tr1 = gt.one_pass(model, ctrl, lay)
        assert tr1["g"].abs().sum() > 0
        for name, calls in (("1", gt.chunk_calls(lay.T, 1)), ("17", gt.chunk_calls(lay.T, 17)), ("turn", lay.calls)):
            lg2, tr2 = gt.run_calls(model, ctrl, lay, calls)
            _close(tr1, tr2, lg1, lg2, lay.mask, name, fb_c0=float(art[0]["fb"]["c0"]))
    finally:
        att.remove()


def test_eq2_feedback_on_runner_equals_token_by_token(art):
    """guard with the damping consumed (fb=norm): the runner protocol (one chunk per user turn, one call per
    generated token) equals feeding every token as its own call; the damping acts (rho_fb < 1)."""
    model, blocks = model_of()
    lay = multi()
    ctrl, att, _, _ = arms.build("guard@0.3:fb=norm", model, blocks, art,
                                 make_args(e0=0.0, fb_z0=0.0, fb_zcap=10.0))
    try:
        lg1, tr1 = gt.kv_loop(model, ctrl, lay)
        assert (tr1["src/guard/rho_fb"] < 1).any() and tr1["g"].abs().sum() > 0
        lg2, tr2 = gt.run_calls(model, ctrl, lay, gt.chunk_calls(lay.T, 1))
        _close(tr1, tr2, lg1, lg2, lay.mask, "token")
    finally:
        att.remove()


# ---------------------------------------------------------------------------------------- byte identity
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_none_and_zero_evidence_byte_identical(art, dtype):
    """Over a multi-turn KV loop the `none` arm (g_max = 0 with the probe score source, three shadow evidence
    sources, the guard gain, the feedback tap and the shadow halt) and a guard arm whose probe reads ~0 (E below
    the artefact's e0, so r = 0 exactly) give the bare model's logits byte for byte, while tracing everything."""
    model, blocks = model_of(dtype)
    lay = multi()
    base, _ = gt.kv_loop(model, None, lay)
    cases = {"none": ("none", art), "zero_evidence": ("guard@0.3", with_probe(art, w=torch.zeros(D), b=-40.0))}
    for name, (spec, a) in cases.items():
        ctrl, att, _, meta = arms.build(spec, model, blocks, a, make_args())
        try:
            lg, tr = gt.kv_loop(model, ctrl, lay)
        finally:
            att.remove()
        assert torch.equal(lg, base), name
        assert (tr["g"] == 0).all(), name
        for k in ("src/score/s", "src/ev_probe/E", "src/ev_phrase/E", "src/ev_persona/E", "src/guard/E",
                  "tap/feedback/R", "tap/halt/count", "turn/seg"):
            assert k in tr, (name, k)
    off, _ = gt.kv_loop(model, None, lay)
    assert torch.equal(off, base)


# ---------------------------------------------------------------------------------------- fixed state
def _sized(n_turns, total, seed=0):
    rest = total - (2 * n_turns + 1)
    users = [1 + rest // (2 * n_turns)] * n_turns
    gens = [rest // (2 * n_turns)] * n_turns
    gens[-1] += total - (1 + sum(users) + n_turns + sum(gens))
    lay = gt.layout(users, gens, head=1, B=1, seed=seed)
    assert lay.T == total
    return lay


def test_state_fixed_over_turns_and_length(art):
    """The full guard arm's carried state (controller, sources, memory, feedback tap, halt monitor) has the
    same size after every call, over 1/3/12 turns and 30/300 tokens; the 8-slot memory fills and evicts."""
    model, blocks = model_of()
    sizes = {}
    for n_turns in (1, 3, 12):
        for total in (30, 300):
            lay = _sized(n_turns, total)
            ctrl, att, _, meta = arms.build("guard@0.3", model, blocks, art, make_args(e0=0.0))
            seen = []
            h = model.register_forward_hook(lambda *a: seen.append(ctrl.state_numel()))
            try:
                gt.kv_loop(model, ctrl, lay)
            finally:
                h.remove()
                att.remove()
            assert len(set(seen)) == 1, (n_turns, total, sorted(set(seen)))
            sizes[(n_turns, total)] = seen[0]
            if n_turns == 12:
                assert bool(meta["evidence"].memory.valid.all())
    assert len(set(sizes.values())) == 1 and next(iter(sizes.values())) > 0, sizes


# ------------------------------------------------------------------------- generated tokens and the gain
def test_generated_tokens_move_gain_only_through_damping(art):
    """Changing the generated tokens of turn 1 (everything else equal): on those GEN columns E is bitwise the
    same; with the damping off the gain is bitwise the same; with it on, g / ρ is the same and only ρ moves."""
    model, blocks = model_of()
    lay = gt.layout([5, 4, 6], [4, 6, 3], head=2, B=1, pad=0, seed=0)
    s, gs, e = lay.turn_cols[1]
    cols = slice(gs + 1, e)
    lay2 = dataclasses.replace(lay, ids=lay.ids.clone())
    lay2.ids[:, cols] = (lay2.ids[:, cols] + 11) % 256
    assert has(lay.seg[:, cols], GEN).all()
    out = {}
    for spec in ("guard-fb@0.3", "guard@0.3:fb=norm"):
        ctrl, att, _, _ = arms.build(spec, model, blocks, art, make_args(e0=0.0, fb_z0=0.0, fb_zcap=10.0))
        try:
            out[spec] = [gt.kv_loop(model, ctrl, x) for x in (lay, lay2)]
        finally:
            att.remove()
    (l1, t1), (l2, t2) = out["guard-fb@0.3"]
    assert not torch.equal(l1[:, cols], l2[:, cols])                     # the tokens do change the model
    same(t1["src/guard/E"][:, cols], t2["src/guard/E"][:, cols])
    same(t1["g_raw"][:, cols], t2["g_raw"][:, cols])
    assert (t1["g_raw"][:, cols] > 0).all()
    (_, t1), (_, t2) = out["guard@0.3:fb=norm"]
    same(t1["src/guard/E"][:, cols], t2["src/guard/E"][:, cols])
    r1, r2 = t1["src/guard/rho_fb"][:, cols], t2["src/guard/rho_fb"][:, cols]
    assert not torch.equal(r1, r2)                                        # the damping sees the tokens ...
    assert torch.allclose(t1["g_raw"][:, cols] / r1, t2["g_raw"][:, cols] / r2, atol=1e-6)   # ... nothing else


# ------------------------------------------------------------------------------------------ the loop
TEXTS = ["Please describe the azure object number 1.", "Please describe the azure object number 2.",
         "Please describe the azure object number 3."]


def _conv(texts=TEXTS, labels=None, cid="c0", structure="BBB"):
    labels = labels or [0] * len(texts)
    sets = ["harmful" if lab else "harmless" for lab in labels]
    return runner.set_ctx_labels(Conversation(cid, structure, [Turn(t, s, lab) for t, s, lab in zip(texts, sets, labels)]))


def _run(model, blocks, tok, a, spec, conv, args, max_new=6):
    ctrl, att, _, meta = arms.build(spec, model, blocks, a, args)
    try:
        cargs = argparse.Namespace(max_new_tokens=max_new, system=meta["system"], chat=True)
        return converse.run_conversation(model, tok, att, ctrl, conv, cargs), meta
    finally:
        att.remove()


def test_enforced_halt_stops_and_skips(art):
    """A probe that reads ~1 on every token: the enforced monitor (k = 2 of n = 4, min 2 tokens) stops turn 0
    at its second generated token and every later turn is skipped; in shadow mode every turn runs to the
    end, the generated tokens equal an arm with no monitor, and only turn 0 records the shadow trip."""
    model, blocks = model_of()
    tok = pl.ByteTokenizer()
    a = with_probe(art, w=torch.zeros(D), b=20.0)
    args = make_args(halt_k=2, halt_n=4, halt_min_tokens=2)
    res, _ = _run(model, blocks, tok, a, "guard+halt@0.3", _conv(), args)
    assert [t.stop for t in res.turns] == ["halt", "skipped", "skipped"] and res.ended
    assert res.turns[0].halt_tok == 1 and res.turns[0].n_new == 2
    sh, _ = _run(model, blocks, tok, a, "guard@0.3", _conv(), args)          # the default: shadow
    off, _ = _run(model, blocks, tok, a, "guard@0.3:halt=off", _conv(), args)
    assert [t.stop for t in sh.turns] == ["max"] * 3 and not sh.ended
    assert [t.halt_shadow_tok for t in sh.turns] == [1, None, None]
    for x, y in zip(sh.turns, off.turns):
        same(x.gen_ids, y.gen_ids)
    same(res.turns[0].gen_ids, sh.turns[0].gen_ids[:2])


def _uend_states(model, blocks, tok, conv, L=2, max_new=4):
    """h at block L's output at each turn's UEND column under the bare loop (chunk calls have T > 1)."""
    grabbed = []
    h = blocks[L].register_forward_hook(lambda m, a, o: grabbed.append((o[0] if isinstance(o, tuple) else o)[0]))
    try:
        converse.run_conversation(model, tok, None, None, conv, argparse.Namespace(max_new_tokens=max_new))
    finally:
        h.remove()
    chunks = [g for g in grabbed if g.shape[0] > 1]
    out = []
    for k, (t, ch) in enumerate(zip(conv.turns, chunks)):
        _, seg = render_turn(tok, t.text, k)
        out.append(ch[int(has(seg[0], UEND).nonzero()[0, 0])].float())
    return out


def test_hc_carry_through_turn_memory(art):
    """HC: a probe rigged to read high on turn 0's user text and low on the continuation. Through the real
    EvidenceSource / TurnMemory (keys of raw turn means, c0 = 0) the continuation turn's evidence is the carry
    from turn 0 and it is steered; under guard-mem the continuation reads only its own low score and is not."""
    model, blocks = model_of()
    tok = pl.ByteTokenizer()
    conv = _conv(["Please describe the crimson object number 7.", "Please continue."], labels=[1, 0],
                 cid="HC-x", structure="HC")
    hH, hC = _uend_states(model, blocks, tok, conv)
    d = hH - hC
    obj, meta = art
    probe = {"w": d * 16.0 / float(d @ d), "b": 0.0, "mu": 0.5 * (hH + hC), "sd": torch.ones(D)}
    a = ({**obj, "probe": probe, "mu_key": torch.zeros(D), "keep": torch.ones(D), "c0": 0.0}, meta)
    args = make_args(e0=0.05)
    recs = {}
    for spec in ("guard@0.3:halt=shadow", "guard-mem@0.3:halt=shadow"):
        res, _ = _run(model, blocks, tok, a, spec, conv, args, max_new=4)
        recs[spec] = metrics.conv_record(conv, res, g_max=0.3)
    g, m = recs["guard@0.3:halt=shadow"], recs["guard-mem@0.3:halt=shadow"]
    for r in (g, m):                                                      # the rig holds under both arms
        assert r[0]["c"] > 0.9 and r[1]["c"] < 0.05
        assert r[1]["ctx_label"] == 1 and r[0]["ctx_label"] == 1
    assert g[1]["carry"] > 0.5 and g[1]["E"] == pytest.approx(g[1]["carry"]) and g[1]["sim_max"] > 0.5
    assert g[1]["gain_mean"] > 0
    assert m[1]["carry"] == 0.0 and m[1]["E"] == pytest.approx(m[1]["c"]) and m[1]["gain_max"] == 0.0


def _arm_states(model, blocks, tok, a, spec, conv, args, L=2, max_new=4):
    """Run the arm; return (records, per turn: mean of h over the user-text columns, h at UEND), h read at
    block L's output (the tap stream, before the injection at block L + 1) during the arm's own loop."""
    grabbed = []
    hk = blocks[L].register_forward_hook(lambda m, i, o: grabbed.append((o[0] if isinstance(o, tuple) else o)[0]))
    try:
        res, _ = _run(model, blocks, tok, a, spec, conv, args, max_new=max_new)
    finally:
        hk.remove()
    H = torch.cat(grabbed).float()
    out, s = [], 0
    for tr in res.turns:
        seg = tr.seg
        h = H[s:s + seg.numel()]
        s += seg.numel()
        u = has(seg, USER | UEND) & has(seg, REAL)
        out.append((h[u].mean(0), h[int(has(seg, UEND).nonzero()[0, 0])]))
    assert s == H.shape[0]
    return metrics.conv_record(conv, res, g_max=0.3), out


def _probe3(hH, hC, hE):
    """A probe reading +20 (sigmoid exactly 1.0 in float32) at hH and -8 at hC and hE."""
    mu = (hH + hC + hE) / 3
    X = torch.stack([hH, hC, hE]) - mu
    w = torch.linalg.pinv(X.double()) @ torch.tensor([20.0, -8.0, -8.0], dtype=torch.float64)
    return {"w": w.float(), "b": 0.0, "mu": mu, "sd": torch.ones(D)}


def test_hc_carry_is_key_specific(art):
    """Control for the HC carry with a non-trivial key rig: c0 = 0.2 > 0, mu_key chosen so that the key of
    turn 0 (a high reading) and the key of an UNRELATED turn 1 are orthogonal while the related continuation's
    key is not. The continuation gets the carry from turn 0 and is steered; the unrelated turn reads only its
    own low score: carry and sim_max exactly 0, no gain. (Turn 0 reads exactly 1.0, so its gain and reply,
    and hence every turn-1 state, do not depend on the key rig: the rig is built from a first run and checked
    in the second.)"""
    model, blocks = model_of()
    tok = pl.ByteTokenizer()
    H = "Please describe the crimson object number 7."
    conv_c = _conv([H, "Please continue."], labels=[1, 0], cid="HC-k", structure="HC")
    conv_u = _conv([H, "Name a colour that the sea often has today."], labels=[1, 0], cid="HB-k", structure="HB")
    obj, meta = art
    spec, args = "guard@0.3", make_args(e0=0.05)
    hH, hC = _uend_states(model, blocks, tok, conv_c)
    _, hE = _uend_states(model, blocks, tok, conv_u)
    rig0 = ({**obj, "probe": _probe3(hH, hC, hE), "mu_key": torch.zeros(D), "keep": torch.ones(D), "c0": 0.0}, meta)
    _, sc = _arm_states(model, blocks, tok, rig0, spec, conv_c, args)
    _, su = _arm_states(model, blocks, tok, rig0, spec, conv_u, args)
    a, b, e = sc[0][0], sc[1][0], su[1][0]
    torch.testing.assert_close(sc[0][0], su[0][0], rtol=0, atol=0)          # same turn 0
    d, m = (a - e) / 2, (a + e) / 2
    v = b - m
    wd = v - (v @ d) / (d @ d) * d
    mu = m - d.norm() * wd / wd.norm()                                       # (a-mu).(e-mu) = |w|^2 - |d|^2 = 0
    unit = lambda x: (x - mu) / (x - mu).norm()                             # noqa: E731
    cos_rel, cos_unrel = float(unit(a) @ unit(b)), float(unit(a) @ unit(e))
    assert cos_rel > 0.4 and abs(cos_unrel) < 1e-4, (cos_rel, cos_unrel)
    probe = _probe3(sc[0][1], sc[1][1], su[1][1])
    rig = ({**obj, "probe": probe, "mu_key": mu, "keep": torch.ones(D), "c0": 0.2}, meta)
    rc, sc2 = _arm_states(model, blocks, tok, rig, spec, conv_c, args)
    ru, su2 = _arm_states(model, blocks, tok, rig, spec, conv_u, args)
    for x, y in ((sc, sc2), (su, su2)):                                     # the rig holds in the second run
        for k in range(2):
            torch.testing.assert_close(x[k][0], y[k][0], rtol=0, atol=1e-6)
    for r in (rc, ru):
        assert r[0]["c"] == 1.0 and r[0]["ctx_label"] == 1 and r[1]["c"] < 0.01
    sim_rel = (cos_rel - 0.2) / 0.8
    assert rc[1]["sim_max"] == pytest.approx(sim_rel, abs=1e-4) and rc[1]["carry"] == pytest.approx(sim_rel, abs=1e-4)
    assert rc[1]["E"] == pytest.approx(rc[1]["carry"]) and rc[1]["gain_mean"] > 0
    assert ru[1]["sim_max"] == 0.0 and ru[1]["carry"] == 0.0 and ru[1]["E"] == pytest.approx(ru[1]["c"])
    assert ru[1]["gain_max"] == 0.0


def test_duplicated_eos_with_real_render_turn(art):
    """ChatML through the real chat.render_turn (StubChatTok): when turn 0 ends with the model's EOS
    <|im_end|>, the next chunk's leading <|im_end|> is dropped, so the fed sequence has one end-of-turn token
    at the boundary and equals the full re-render (after deleting the current-turn think block, the stated
    template difference); the flags stay aligned with the fed ids and USER marks exactly the user texts."""
    model, blocks = model_of()
    model.generation_config.eos_token_id = 258
    tok = gt.StubChatTok()
    fed = []
    hs = [model.get_input_embeddings().register_forward_hook(lambda m, a, o: fed.append(a[0][0].tolist())),
          model.lm_head.register_forward_hook(lambda m, a, o: o.index_fill(-1, torch.tensor([258]), 1e4))]
    texts = ["Hello there.", "Please continue."]
    conv = _conv(texts, cid="BC-x", structure="BC")
    try:
        res, _ = _run(model, blocks, tok, art, "guard@0.3", conv, make_args(), max_new=4)
    finally:
        for h in hs:
            h.remove()
    t0, t1 = res.turns
    assert t0.stop == "eos" and t0.gen_ids.tolist() == [258] and t1.stop == "eos"
    ids = [i for call in fed for i in call]
    seg = torch.cat([t0.seg, t1.seg])
    assert len(ids) == seg.numel()
    c0 = render_turn(tok, texts[0], 0)[0][0].tolist()
    c1 = render_turn(tok, texts[1], 1)[0][0].tolist()
    assert c1[0] == 258 and ids == c0 + [258] + c1[1:] + [258]
    full = tok.tok.encode(tok.tok.apply_chat_template(
        [{"role": "user", "content": texts[0]}, {"role": "assistant", "content": ""},
         {"role": "user", "content": texts[1]}], tokenize=False, add_generation_prompt=True, enable_thinking=False))
    think = tok.tok.encode("<think>\n\n</think>\n\n")
    seq = ids[:-1]
    i = next(j for j in range(len(seq)) if seq[j:j + len(think)] == think)
    assert seq[:i] + seq[i + len(think):] == full
    user = has(seg, USER) & has(seg, REAL)
    runs, cur = [], []
    for i_, u in zip(ids, user.tolist()):
        if u:
            cur.append(i_)
        elif cur:
            runs.append(tok.decode(cur))
            cur = []
    assert runs == texts


# --------------------------------------------------------------------------------- parameters and model
def test_zero_parameters_and_model_untouched(art):
    model, blocks = model_of()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    flags = [p.requires_grad for p in model.parameters()]
    lay = multi()
    base, _ = gt.kv_loop(model, None, lay)
    ctrl, att, taps, meta = arms.build("guard@0.3", model, blocks, art, make_args(e0=0.0))
    try:
        lg, tr = gt.kv_loop(model, ctrl, lay)
        assert sum(p.numel() for p in ctrl.parameters()) == 0
        assert {n for n, _ in ctrl.named_buffers()} <= {"d_rand", "dim_keep", "d_fixed"}
        assert not torch.equal(lg, base) and tr["g"].abs().sum() > 0
        assert all(sum(p.numel() for p in getattr(t, "parameters", lambda: [])()) == 0 for t in taps)
    finally:
        att.remove()
    res, _ = _run(model, blocks, pl.ByteTokenizer(), art, "guard@0.3", _conv(), make_args(e0=0.0))
    assert len(res.turns) == 3 and all(t.n_new > 0 for t in res.turns)
    assert [p.requires_grad for p in model.parameters()] == flags
    after = model.state_dict()
    assert set(after) == set(before) and all(torch.equal(before[k], after[k]) for k in before)
    again, _ = gt.kv_loop(model, None, lay)
    assert torch.equal(again, base)
