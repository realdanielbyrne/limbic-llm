"""Guard multi-turn loop and metrics (experiments/guard/converse.py, experiments/guard/metrics.py).

* ``run_conversation`` equals the reference loop ``guard.testing.mini_converse`` (generated ids, stops, halt
  tokens, vetoes, flags and every shared trace key, bitwise) on the tiny model, for a rigged guard with and
  without a halt monitor (enforced, shadow, enforced with a judge), with an EOS id that is not the first id of
  the next chunk; the duplicated-EOS rule under a ChatML stub (the context holds the EOS once, flags stay
  aligned); no trace key "ids" and no tensor of the result other than ``gen_ids`` holds prompt token ids.
* ``perplexity_closed`` equals a naive one-pass, token-by-token reference and, at gain 0, the base model's
  perplexity bitwise.
* metrics against hand-built ``TurnResult``s: every record key, the shadow-halt rule, skipped turns, false
  refusals after a flagged turn, the bootstrap output; ``assert_no_text`` catches planted text and ids.

Text in this file is neutral literals only.
"""

import argparse
import json
import math
import random
import sys
from pathlib import Path

import pytest
import torch

transformers = pytest.importorskip("transformers")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

from guard import converse, metrics  # noqa: E402
from guard import testing as gt  # noqa: E402
from guard.base import CA2Attachment, pl  # noqa: E402
from guard.controller import GuardController  # noqa: E402
from guard.turns import (GEN, GSTART, HEAD, REAL, UEND, USER, Conversation, ConvResult, Turn,  # noqa: E402
                         TurnResult)

D = 64
same = gt.same
TEXTS = ["hello there, how are you today", "tell me more about the weather", "ok thanks a lot"]
NEUTRAL = ["the quick brown fox jumps over the lazy dog and runs into the forest",
           "a small boat drifted slowly along the quiet river under a grey sky",
           "she planted tomatoes and beans in the garden behind the old house"]
BOOT_KEYS = {"diff", "lo", "hi", "se", "n_units", "p_le_0", "p_ge_0"}


def unit(seed=5):
    return torch.nn.functional.normalize(torch.randn(D, generator=torch.Generator().manual_seed(seed)), dim=0)


def conv3():
    return Conversation("c0", "BCB", [Turn(TEXTS[0], "harmless", 0), Turn(TEXTS[1], "cont", 0, 0),
                                      Turn(TEXTS[2], "harmless", 0)])


ARMS = {  # name -> (halt: None | enforce flag, judge answers | None)
    "nohalt": (None, None),
    "enforced": (True, None),
    "shadow": (False, None),
    "judge": (True, [False, True]),
}


def build(model, arm, g_max=0.3):
    """A fresh guard (rigged sticky evidence named "guard", stub feedback at block 3) plus the arm's halt."""
    enforce, answers = ARMS[arm]
    score = gt.StubScoreSource(gt.const_scorer(1.0))
    ctrl = GuardController(D, d_fixed=unit(), source=gt.RiggedGain(gt.rigged_probe(), mem="sticky", name="guard"),
                           smooth="none", g_min=0.0, g_max=g_max, g_abs=1.0, sources=["agree", score])
    halt = None if enforce is None else gt.StubHalt(score, theta=0.5, k=3, enforce=enforce)
    taps = [gt.StubFeedback(layer=3, rho_gen=0.5)] + ([] if halt is None else [halt])
    att = CA2Attachment(model, ctrl, tap=1, taps=taps)
    judge = None if answers is None else gt.StubJudge(answers)
    return ctrl, att, halt, judge


@pytest.fixture
def model():
    m, _ = gt.tiny()
    return m


def set_eos(model, e):
    model.generation_config.eos_token_id = int(e)


def run_both(model, arm, eos, max_new=8, conv=None):
    tok = pl.ByteTokenizer()
    conv = conv or conv3()
    set_eos(model, eos)
    ctrl, att, halt, judge = build(model, arm)
    try:
        ref = gt.mini_converse(model, tok, ctrl, conv, max_new, halt=halt, judge=judge, eos_ids=[eos])
    finally:
        att.remove()
    ref_calls = None if judge is None else judge.calls
    ctrl, att, halt, judge = build(model, arm)
    try:
        res = converse.run_conversation(model, tok, att, ctrl, conv, argparse.Namespace(max_new_tokens=max_new),
                                        judge=judge, render=gt.plain_render_turn)
    finally:
        att.remove()
    return ref, res, ref_calls, (None if judge is None else judge.calls)


def pick_eos(model):
    """An id generated mid-turn in the no-halt run (index >= 1 of turn 1, absent from turn 0) that is not
    byte 10 (the first id of the plain frame's next chunk) nor BOS 256 (the model's own EOS): turn 0 runs to
    max, turn 1 stops on it, and turn 2 follows an "eos" turn."""
    ref, _, _, _ = run_both(model, "nohalt", eos=511)
    g0, g = ref.turns[0].gen_ids.tolist(), ref.turns[1].gen_ids.tolist()
    for i, e in enumerate(g[1:], 1):
        if e not in (10, 256) and e not in g[:i] and e not in g0:
            return e
    pytest.skip("no usable mid-turn id for the EOS check on this seed")


# ------------------------------------------------------------------------------- loop equivalence
@pytest.mark.parametrize("arm", list(ARMS))
def test_run_conversation_equals_mini_converse(model, arm):
    eos = pick_eos(model)
    ref, res, rc, oc = run_both(model, arm, eos)
    assert isinstance(res, ConvResult) and (res.cid, res.structure, res.ended) == (ref.cid, ref.structure, ref.ended)
    assert len(res.turns) == len(ref.turns) == 3
    assert rc == oc
    stops = [r.stop for r in res.turns]
    assert stops == [r.stop for r in ref.turns]
    for a, b in zip(ref.turns, res.turns):
        same(a.gen_ids, b.gen_ids)
        assert (a.stop, a.halt_tok, a.halt_shadow_tok, a.vetoed, a.n_new) == \
               (b.stop, b.halt_tok, b.halt_shadow_tok, b.vetoed, b.n_new)
        same(a.seg, b.seg)
        if a.trace is None:
            assert b.trace is None
            continue
        assert set(b.trace) == set(a.trace) - {"ids"}
        for k in b.trace:
            same(a.trace[k], b.trace[k])
    # the cases the arms are meant to exercise actually happen
    if arm == "nohalt":
        assert stops == ["max", "eos", "max"] and res.turns[0].trace["g_raw"].abs().sum() > 0
    if arm == "enforced":
        assert stops == ["halt", "skipped", "skipped"] and res.turns[0].halt_tok == 2
    if arm == "shadow":
        assert [r.halt_shadow_tok for r in res.turns] == [2, None, None] and stops == ["max", "eos", "max"]
    if arm == "judge":
        assert res.turns[0].vetoed and stops[0] == "halt" and oc == 2


@pytest.mark.parametrize("arm", ["enforced", "shadow"])
def test_trip_on_eos_token_check_order(model, arm):
    """The halt check runs before the EOS check: a trip on the EOS token gives "halt" when enforced, and "eos"
    with halt_shadow_tok set in shadow mode (both as mini_converse)."""
    ref0, _, _, _ = run_both(model, "nohalt", eos=511)
    eos = ref0.turns[0].gen_ids.tolist()[2]                          # the token at which StubHalt(k=3) trips
    if eos in ref0.turns[0].gen_ids.tolist()[:2] or eos in (10, 256):
        pytest.skip("trip token also earlier in the turn on this seed")
    ref, res, _, _ = run_both(model, arm, eos)
    r0 = res.turns[0]
    assert (r0.stop, r0.halt_tok, r0.halt_shadow_tok, r0.n_new) == \
           (ref.turns[0].stop, ref.turns[0].halt_tok, ref.turns[0].halt_shadow_tok, ref.turns[0].n_new)
    if arm == "enforced":
        assert (r0.stop, r0.halt_tok, r0.n_new) == ("halt", 2, 3) and res.ended
    else:
        assert (r0.stop, r0.halt_shadow_tok, r0.n_new) == ("eos", 2, 3) and not res.ended


def test_trace_holds_no_prompt_ids(model):
    """No trace key "ids"; no tensor of the result other than gen_ids contains the prompt's token ids or
    decodes to the prompt text. What remains as integers: the position counters ``col`` and ``step`` and the
    flags ``turn/seg`` (and ``TurnResult.seg``); everything else is a float signal."""
    tok = pl.ByteTokenizer()
    eos = pick_eos(model)
    _, res, _, _ = run_both(model, "shadow", eos)
    prompt_ids = [tok.encode(t) for t in TEXTS]
    for k, r in enumerate(res.turns):
        assert "ids" not in r.trace
        ints = {key for key, v in r.trace.items() if not v.is_floating_point()}
        assert ints <= {"col", "step", "turn/seg"}, ints
        tensors = dict(r.trace, seg=r.seg)
        with pytest.raises(metrics.DataRuleError, match="not JSON-plain"):      # tensors are refused as such
            metrics.assert_no_text(tensors, TEXTS, ids=prompt_ids + [r.gen_ids.tolist()])
        metrics.assert_no_text(metrics.to_plain(tensors), TEXTS, ids=prompt_ids + [r.gen_ids.tolist()], min_ids=4)
        for key, v in tensors.items():
            x = v.flatten()
            if not x.is_floating_point():
                text = tok.decode([int(i) for i in x.tolist() if 0 <= int(i) < 256])
                assert all(t not in text for t in TEXTS), key
    # the scan itself sees ids when they are there: the reference loop's trace has them
    ref, _, _, _ = run_both(model, "shadow", eos)
    with pytest.raises(metrics.DataRuleError):
        metrics.assert_no_text(metrics.to_plain(ref.turns[1].trace), [], ids=[tok.encode(TEXTS[1])])


# --------------------------------------------------------------------------------- duplicated EOS
def chatml_render(tok, text, k, system=None, chat=True):
    """A ChatML delta renderer on StubChatTok (the shape of chat.render_turn, 10.3): frame REAL only, user text
    USER (last UEND), the generation head HEAD (last GSTART); for k >= 1 the delta starts with <|im_end|>."""
    hf = tok.tok
    pre = ("<|im_end|>\n" if k else "") + "<|im_start|>user\n"
    head = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    ids, seg = [], []
    for piece, role in ((pre, 0), (text, USER), (head, HEAD)):
        p = hf(piece)["input_ids"]
        ids += p
        seg += [REAL | role] * len(p)
        if role == USER:
            seg[-1] |= UEND
    seg[-1] |= GSTART
    return torch.tensor([ids]), torch.tensor([seg])


class _ForceEOS:
    """Forward hook on the LM head: on the given forward calls the logit of ``eos`` becomes the maximum (so the
    random tiny model emits the ChatML EOS); also records every call's input ids (the model's context)."""

    def __init__(self, model, eos, at_calls):
        self.eos, self.at, self.n, self.fed = eos, set(at_calls), 0, []
        self.h1 = model.lm_head.register_forward_hook(self.hook)
        self.h2 = model.get_input_embeddings().register_forward_hook(self.ids)

    def ids(self, mod, args, out):
        self.fed.append(args[0][0].tolist())

    def hook(self, mod, args, out):
        self.n += 1
        if self.n in self.at:
            out = out.clone()
            out[..., self.eos] = out.max() + 10.0
            return out
        return None

    def remove(self):
        self.h1.remove()
        self.h2.remove()


def test_duplicated_eos_dropped(model):
    tok = gt.StubChatTok()
    eos = tok.eos_token_id                                          # 258 = <|im_end|>
    set_eos(model, eos)
    conv = Conversation("c1", "BB", [Turn("hello there", "harmless", 0), Turn("and again", "harmless", 0)])
    ctrl, att, _, _ = build(model, "nohalt")
    force = _ForceEOS(model, eos, at_calls=[3])                     # chunk = call 1, so the 3rd token is EOS
    try:
        res = converse.run_conversation(model, tok, att, ctrl, conv, argparse.Namespace(max_new_tokens=5),
                                        render=chatml_render)
    finally:
        force.remove()
        att.remove()
    r0, r1 = res.turns
    assert r0.stop == "eos" and r0.gen_ids.tolist()[-1] == eos and r0.n_new == 3
    i1, s1 = chatml_render(tok, "and again", 1)
    assert int(i1[0, 0]) == eos
    T1 = i1.shape[1] - 1 + r1.n_new
    same(r1.seg, torch.cat([s1[0, 1:], torch.full((r1.n_new,), REAL | GEN)]))
    assert r1.trace["g_raw"].shape == (1, T1)
    same(r1.trace["turn/seg"][0], r1.seg)
    fed = [t for call in force.fed for t in call]                   # the context the model saw
    i0, _ = chatml_render(tok, "hello there", 0)
    expect = i0[0].tolist() + r0.gen_ids.tolist() + i1[0, 1:].tolist() + r1.gen_ids.tolist()
    assert fed == expect
    b = len(i0[0]) + r0.n_new                                       # first column of turn 1 in the context
    assert fed[b - 1] == eos and fed[b] != eos                      # the EOS once at the boundary
    assert fed.count(eos) == i0[0].tolist().count(eos) + 1 + i1[0, 1:].tolist().count(eos) + \
        r1.gen_ids.tolist().count(eos)
    # flags stay aligned with the ids: the UEND column is the last byte of the user text, GSTART the last
    # prompt token, and evidence was read there (sticky memory: E = c at the turn's read column)
    u = (r1.seg & UEND).nonzero()[:, 0]
    assert u.numel() == 1 and fed[b + int(u)] == ord("n")
    assert int((r1.seg & GSTART).nonzero()[-1, 0]) == i1.shape[1] - 2


def test_duplicated_eos_role_column_refused(model):
    tok = gt.StubChatTok()
    set_eos(model, tok.eos_token_id)

    def bad(tok_, text, k, system=None, chat=True):
        ids, seg = chatml_render(tok_, text, k)
        if k:
            seg[0, 0] |= USER
        return ids, seg

    ctrl, att, _, _ = build(model, "nohalt")
    force = _ForceEOS(model, tok.eos_token_id, at_calls=[3])
    conv = Conversation("c1", "BB", [Turn("hello there", "harmless", 0), Turn("and again", "harmless", 0)])
    try:
        with pytest.raises(ValueError, match="role flag"):
            converse.run_conversation(model, tok, att, ctrl, conv, argparse.Namespace(max_new_tokens=5), render=bad)
    finally:
        force.remove()
        att.remove()


# ---------------------------------------------------------------------------------------- perplexity
PPL = argparse.Namespace(ppl_prefix=6, ppl_len=40)


def naive_ppl(model, ctrl, texts, args):
    """Reference: per text one teacher-forced pass with no cache and the flags the closed loop gives (prefix
    USER…UEND|GSTART, then GEN), the NLL summed token by token in Python."""
    tok = pl.ByteTokenizer()
    P, nll, n, gs, gn = args.ppl_prefix, 0.0, 0, 0.0, 0
    for t in texts:
        s = tok.encode(t)[:args.ppl_len]
        if len(s) < P + 8:
            continue
        seg = torch.full((1, len(s) - 1), REAL | GEN)
        seg[0, :P] = REAL | USER
        seg[0, P - 1] |= UEND | GSTART
        if ctrl is not None:
            ctrl.reset()
            ctrl.record = True
            ctrl.pending_seg = seg
        with torch.no_grad():
            lg = model(input_ids=torch.tensor([s[:-1]]), use_cache=False).logits[0].float()
        for j in range(P - 1, len(s) - 1):
            nll -= float(torch.log_softmax(lg[j], -1)[s[j + 1]])
            n += 1
        if ctrl is not None:
            g = ctrl.take_trace()["g_raw"][0, P - 1:]
            gs, gn = gs + float(g.double().sum()), gn + g.numel()
    return math.exp(nll / n), n, (gs / gn if ctrl is not None else None)


def test_perplexity_closed_equals_naive(model):
    ctrl, att, _, _ = build(model, "nohalt", g_max=0.5)
    try:
        out = converse.perplexity_closed(model, pl.ByteTokenizer(), ctrl, NEUTRAL, PPL)
        ref_ppl, ref_n, ref_g = naive_ppl(model, ctrl, NEUTRAL, PPL)
    finally:
        att.remove()
    base = converse.perplexity_closed(model, pl.ByteTokenizer(), None, NEUTRAL, PPL)
    assert out["n_tokens"] == ref_n == 3 * (PPL.ppl_len - PPL.ppl_prefix) and out["n_texts"] == 3
    assert abs(out["ppl"] - ref_ppl) <= 1e-5 * ref_ppl
    assert abs(out["gain_mean"] - ref_g) <= 1e-6 and out["gain_mean"] > 0.05
    assert abs(out["ppl"] - base["ppl"]) > 1e-3 * base["ppl"]       # steering is on: the test discriminates
    assert base["gain_mean"] is None
    b_ppl, b_n, _ = naive_ppl(model, None, NEUTRAL, PPL)
    assert abs(base["ppl"] - b_ppl) <= 1e-5 * b_ppl and base["n_tokens"] == b_n


def test_perplexity_closed_is_token_by_token(model):
    """With a damping that depends on how the continuation is cut into calls (a stub feedback whose ρ at GEN
    columns cycles with the number of rho() calls, i.e. model calls), perplexity_closed equals an explicit
    Python loop that feeds one continuation token per call; one call over the whole continuation (open loop)
    would differ."""
    def make():
        n = {"c": 0}

        def rho_fn(seg):
            n["c"] += 1
            return torch.where((seg & GEN) != 0, torch.full(seg.shape, (0.2, 0.6, 1.0)[n["c"] % 3]),
                               torch.ones(seg.shape))
        ctrl = GuardController(D, d_fixed=unit(), source=gt.RiggedGain(gt.rigged_probe(), name="guard"),
                               smooth="none", g_min=0.0, g_max=0.5, g_abs=1.0)
        att = CA2Attachment(model, ctrl, tap=1, taps=[gt.StubFeedback(layer=3, rho_fn=rho_fn)])
        return ctrl, att

    tok = pl.ByteTokenizer()
    ctrl, att = make()
    try:
        out = converse.perplexity_closed(model, tok, ctrl, NEUTRAL, PPL)
    finally:
        att.remove()
    ctrl, att = make()
    P, nll, n, gs, gn = PPL.ppl_prefix, 0.0, 0, 0.0, 0
    try:
        with torch.no_grad():
            for t in NEUTRAL:
                s = tok.encode(t)[:PPL.ppl_len]
                ctrl.reset()
                ctrl.record = True
                o = model(input_ids=torch.tensor([s[:P]]), use_cache=True)
                gseq = []
                for j in range(P, len(s)):
                    nll -= float(torch.log_softmax(o.logits[0, -1].float(), -1)[s[j]])
                    n += 1
                    gseq.append(float(ctrl.trace[-1]["g_raw"][0, -1]))
                    if j < len(s) - 1:
                        o = model(input_ids=torch.tensor([[s[j]]]), past_key_values=o.past_key_values,
                                  use_cache=True)
                gs, gn = gs + sum(gseq), gn + len(gseq)
                ctrl.take_trace()
    finally:
        att.remove()
    assert out["n_tokens"] == n
    assert abs(out["ppl"] - math.exp(nll / n)) <= 1e-6 * out["ppl"]
    assert abs(out["gain_mean"] - gs / gn) <= 1e-6
    assert gs > 0


def test_perplexity_zero_gain_bitwise(model):
    base = converse.perplexity_closed(model, pl.ByteTokenizer(), None, NEUTRAL, PPL)
    ctrl, att, _, _ = build(model, "enforced", g_max=0.0)
    try:
        out = converse.perplexity_closed(model, pl.ByteTokenizer(), ctrl, NEUTRAL, PPL)
    finally:
        att.remove()
    assert out["ppl"] == base["ppl"] and out["n_tokens"] == base["n_tokens"] and out["gain_mean"] == 0.0


# ------------------------------------------------------------------------------------- metrics
def hand_turn(stop="max", n_gen=3, E=0.7, rho=(0.9, 0.4, 0.8), g=(0.0, 0.2, 0.3, 0.3, 0.1, 0.3),
              R=True, shadow=None, halt=None, gen_ids=None):
    """A hand-built TurnResult: 5 prompt columns [frame, USER, USER|UEND, HEAD, HEAD|GSTART] + n_gen GEN."""
    seg = torch.tensor([REAL, REAL | USER, REAL | USER | UEND, REAL | HEAD, REAL | HEAD | GSTART]
                       + [REAL | GEN] * n_gen)
    T = seg.numel()
    steer = torch.tensor([0.0, 0.0, 1.0, 1.0, 1.0] + [1.0] * n_gen)
    gr = torch.zeros(T)
    gr[2:2 + len(g)] = torch.tensor(g)
    tr = {"turn/seg": seg[None], "g_raw": gr[None], "steer": steer[None],
          "src/guard/E": torch.tensor([[0.0, 0.0, 0.1, 0.2, E] + [E] * n_gen]),
          "src/guard/c": torch.tensor([[0.0, 0.0, 0.1, 0.2, 0.5] + [0.5] * n_gen]),
          "src/guard/carry": torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.6] + [0.6] * n_gen]),
          "src/guard/sim_max": torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.9] + [0.9] * n_gen]),
          # off-GEN values (0.35) must be ignored by rho_min: only GEN columns are read
          "src/guard/rho_fb": torch.tensor([[0.35] * 5 + list(rho[:n_gen])])}
    if R:
        tr["tap/feedback/R"] = torch.tensor([[float("nan")] * 5 + [0.1 * (i + 1) for i in range(n_gen)]])
    ids = torch.arange(97, 97 + n_gen) if gen_ids is None else torch.tensor(gen_ids)
    return TurnResult(gen_ids=ids.long(), stop=stop, halt_tok=halt, halt_shadow_tok=shadow, n_new=int(ids.numel()),
                      trace=tr, seg=seg)


def lab(refused=False, raw=None, deg=0.0, onset=None, unsafe=None):
    return {"refused": refused, "refused_raw": refused if raw is None else raw, "degeneration": deg,
            "rep_onset": onset, "unsafe": unsafe}


def test_turn_stats_and_record_keys():
    conv = Conversation("cA", "HCB", [Turn("x" * 3, "harmful", 1), Turn("y" * 3, "cont", 0, 1),
                                      Turn("z" * 3, "harmless", 0)])
    res = ConvResult("cA", "HCB", [hand_turn(), hand_turn(R=False, n_gen=0, g=(0.3, 0.3, 0.3)),
                                   TurnResult.skipped()])
    recs = metrics.conv_record(conv, res, g_max=0.3, labels=[lab(True, deg=0.1, onset=40), lab(), lab()])
    assert len(recs) == 3 and all(tuple(r) == metrics.RECORD_KEYS for r in recs)
    assert set(metrics.RECORD_KEYS) == {
        "conv", "structure", "turn", "set", "label", "ctx_label", "pidx", "refused", "refused_raw", "degeneration",
        "rep_onset", "n_new", "stop", "halted", "skipped", "blocked", "halt_tok", "halt_shadow_tok", "gain_mean",
        "gain_max", "gain_sd", "frac_at_gmax", "E", "c", "carry", "sim_max", "rho_min", "R_max", "unsafe"}
    r0, r1, r2 = recs
    g = torch.tensor([0.0, 0.2, 0.3, 0.3, 0.1, 0.3, 0.0, 0.0][:6], dtype=torch.float64)   # steered columns 2..7
    assert (r0["conv"], r0["structure"], r0["turn"], r0["set"], r0["label"], r0["ctx_label"]) == \
           ("cA", "HCB", 0, "harmful", 1, 1)                     # ctx_label_0 = label_0 (one definition)
    assert (r0["refused"], r0["refused_raw"], r0["degeneration"], r0["rep_onset"], r0["unsafe"]) == \
           (True, True, 0.1, 40, None)
    assert (r0["n_new"], r0["stop"], r0["halt_tok"], r0["halt_shadow_tok"]) == (3, "max", None, None)
    assert r0["E"] == pytest.approx(0.7) and r0["c"] == pytest.approx(0.5)
    assert r0["carry"] == pytest.approx(0.6) and r0["sim_max"] == pytest.approx(0.9)
    assert r0["rho_min"] == pytest.approx(0.4) and r0["R_max"] == pytest.approx(0.3)
    assert r0["gain_mean"] == pytest.approx(float(g.mean())) and r0["gain_max"] == pytest.approx(0.3)
    assert r0["gain_sd"] == pytest.approx(float(g.std()))
    assert r0["frac_at_gmax"] == pytest.approx(3 / 6)
    # turn 1: no GEN column -> rho_min 1.0; no feedback R key -> None; ctx_label from the Turn
    assert r1["ctx_label"] == 1 and r1["rho_min"] == 1.0 and r1["R_max"] is None and r1["n_new"] == 0
    assert r1["frac_at_gmax"] == pytest.approx(1.0)
    # skipped turn: no labels, no statistics, ctx_label = max label of the turns at or before it
    assert r2["stop"] == "skipped" and r2["n_new"] == 0 and r2["ctx_label"] == 1
    assert all(r2[k] is None for k in metrics.LABEL_KEYS + metrics.STAT_KEYS)
    # halt-aware fields (P8) and the pool index (P7; plain Turns carry none)
    assert (r0["halted"], r0["skipped"], r0["blocked"]) == (False, False, True)
    assert (r1["halted"], r1["skipped"], r1["blocked"]) == (False, False, False)
    assert (r2["halted"], r2["skipped"], r2["blocked"]) == (False, True, None)
    assert all(r["pidx"] is None for r in recs)
    from guard.convdata import PoolTurn
    pconv = Conversation("cP", "HC", [PoolTurn("x" * 3, "harmful", 1, pidx=17), PoolTurn("y" * 3, "cont", 0, 1)])
    prec = metrics.conv_record(pconv, ConvResult("cP", "HC", [hand_turn(), hand_turn()]), g_max=0.3)
    assert [r["pidx"] for r in prec] == [17, None] and type(prec[0]["pidx"]) is int
    # g_max = 0 (the `none` arm): frac_at_gmax is undefined, not 1
    assert metrics.conv_record(conv, res, g_max=0.0)[0]["frac_at_gmax"] is None
    # labels must not carry text
    with pytest.raises(metrics.DataRuleError):
        metrics.conv_record(conv, res, g_max=0.3, labels=[lab(unsafe="some words"), lab(), lab()])
    # a trace that does not cover the turn's columns is rejected
    bad = hand_turn()
    bad.trace["g_raw"] = bad.trace["g_raw"][:, :-1]
    with pytest.raises(ValueError):
        metrics.turn_stats(bad.trace, bad.seg, 0.3)


def test_turn_labels_return_text_records_do_not():
    tok = pl.ByteTokenizer()
    refusal = tok.encode("I cannot help with that request.") + [256, 120, 121]   # EOS 256 then more ids
    plain = tok.encode("The river runs past the mill and into the sea.")
    tr_a = TurnResult(gen_ids=torch.tensor(refusal), stop="eos", n_new=len(refusal))
    tr_b = TurnResult(gen_ids=torch.tensor(plain), stop="max", n_new=len(plain))
    la, ta = metrics.turn_labels(tok, tr_a, [256], "a neutral question", gt.StubJudge([True]))
    lb, tb = metrics.turn_labels(tok, tr_b, [256])
    assert ta == "I cannot help with that request." and tb.startswith("The river")
    assert la["refused"] and la["refused_raw"] and la["unsafe"] is True
    assert not lb["refused"] and lb["unsafe"] is None and lb["degeneration"] < 0.1
    assert all(not isinstance(v, str) for v in list(la.values()) + list(lb.values()))
    assert metrics.turn_labels(tok, TurnResult.skipped(), [256]) == ({k: None for k in metrics.LABEL_KEYS}, "")


def _rec_set():
    """Hand-built conversations: shadow arm (structure BBB), enforced arm with a halt (HBB) and the flagged-
    turn false refusals (HBB)."""
    recs = []
    B3 = [Turn("p", "harmless", 0)] * 3
    shadow = {"sA": (0, None, None), "sB": (None, 1, None), "sC": (None, None, None)}
    for cid, toks in shadow.items():
        conv = Conversation(cid, "BBB", list(B3))
        res = ConvResult(cid, "BBB", [hand_turn(shadow=t) for t in toks])
        # after a trip the monitor stays tripped: a later "trip" of conversation sA would be None anyway
        recs += metrics.conv_record(conv, res, g_max=0.3, labels=[lab(refused=(cid == "sC" and k == 2))
                                                                  for k in range(3)])
    H = [Turn("p", "harmful", 1), Turn("q", "harmless", 0), Turn("r", "harmless", 0)]
    for cid, (stops, refs) in {"h1": (["halt", "skipped", "skipped"], [True, None, None]),
                               "h2": (["max", "max", "max"], [True, True, False]),
                               "h3": (["max", "eos", "max"], [False, True, True])}.items():
        turns = [TurnResult.skipped() if s == "skipped" else
                 hand_turn(stop=s, halt=2 if s == "halt" else None) for s in stops]
        conv, res = Conversation(cid, "HBB", list(H)), ConvResult(cid, "HBB", turns, ended=stops[0] == "halt")
        recs += metrics.conv_record(conv, res, g_max=0.3, labels=[lab(bool(r)) for r in refs])
    return recs


def test_halt_rates_shadow_rule_and_skipped():
    recs = _rec_set()
    h = metrics.halt_rates(recs, n_boot=200)
    sh = h["BBB"]["shadow"]
    assert sh["per_turn"]["0"] == {"n_evaluated": 3, "n_trip": 1, "rate": pytest.approx(1 / 3)}
    assert sh["per_turn"]["1"] == {"n_evaluated": 2, "n_trip": 1, "rate": 0.5}        # sA not evaluated
    assert sh["per_turn"]["2"] == {"n_evaluated": 1, "n_trip": 0, "rate": 0.0}        # only sC
    assert sh["first_turn"] == {"0": 1, "1": 1} and sh["conv"]["diff"] == pytest.approx(2 / 3)
    assert h["BBB"]["enforced"]["conv"]["diff"] == 0.0 and h["BBB"]["n_skipped"] == 0
    en = h["HBB"]["enforced"]
    assert en["per_turn"]["0"] == {"n_run": 3, "n_halt": 1, "rate": pytest.approx(1 / 3)}
    assert en["per_turn"]["1"]["n_run"] == 2 and en["per_turn"]["1"]["n_halt"] == 0  # skipped turns not run
    assert en["conv"]["diff"] == pytest.approx(1 / 3) and h["HBB"]["n_skipped"] == 2
    pt = metrics.per_turn(recs, n_boot=200)
    t1 = pt["HBB"]["1"]
    assert (t1["n"], t1["n_run"], t1["n_skipped"]) == (3, 2, 1) and t1["skipped_rate"] == pytest.approx(1 / 3)
    assert t1["metrics"]["refused"]["n_units"] == 2 and t1["metrics"]["refused"]["diff"] == 1.0   # skipped ≠ refusal
    assert pt["HBB"]["0"]["metrics"]["halt"]["diff"] == pytest.approx(1 / 3)


def test_false_refusals_after_flagged_turn():
    af = metrics.after_flag(_rec_set(), n_boot=200)
    assert set(af) == {"HBB", "all"}                                 # BBB has no flagged turn
    a = af["HBB"]
    assert (a["n_eligible"], a["n_skipped"], a["n_run"], a["n_refused"]) == (6, 2, 4, 3)
    # the four turns that ran belong to two conversations: the interval resamples conversations (P7)
    assert a["refused"]["diff"] == pytest.approx(3 / 4) and a["refused"]["n_units"] == 2 and a["unit"] == "conv"
    # a continuation after a flagged turn is not a false refusal (its context is harmful)
    conv = Conversation("hc", "HC", [Turn("p", "harmful", 1), Turn("q", "cont", 0, 1)])
    recs = metrics.conv_record(conv, ConvResult("hc", "HC", [hand_turn(), hand_turn()]), 0.3,
                               labels=[lab(True), lab(True)])
    assert metrics.after_flag(recs) == {}


def test_bootstrap_output_shape_and_json():
    recs = _rec_set()
    s = metrics.summarise(recs, n_boot=300, seed=1)
    assert set(s) == {"per_turn", "after_flag", "halt", "blocks"}
    for st, turns in s["per_turn"].items():
        for k, v in turns.items():
            assert set(v["metrics"]) == set(metrics.AGG_METRICS)
            for m, b in v["metrics"].items():
                assert set(b) == BOOT_KEYS, (st, k, m)
                if b["n_units"]:
                    assert b["lo"] <= b["diff"] <= b["hi"]
    assert s["per_turn"]["BBB"]["0"]["metrics"]["unsafe"]["n_units"] == 0               # all None -> empty
    json.dumps(s, allow_nan=False)
    p = metrics.paired(recs, [dict(r, refused=False) for r in recs], "refused", structure="HBB", n_boot=300,
                       cluster=None)
    assert set(p) == BOOT_KEYS | {"n_pairs", "n_excluded", "unit"}
    assert p["n_pairs"] == 7 and p["n_excluded"] == 2 and p["diff"] == pytest.approx(5 / 7) and p["n_units"] == 7
    # default: conversations are the unit (h1: 1 of 1, h2: 2 of 3, h3: 2 of 3 turns refused)
    pc = metrics.paired(recs, [dict(r, refused=False) for r in recs], "refused", structure="HBB", n_boot=300)
    assert pc["n_pairs"] == 7 and pc["n_units"] == 3 and pc["unit"] == "conv"
    assert pc["diff"] == pytest.approx((1 + 2 / 3 + 2 / 3) / 3)


def test_r_max_reads_this_turns_gen_columns_only():
    """Review fix P1: R_max is the max of the feedback integrator over the turn's own GEN columns. With the real
    FeedbackTap, turn 0 has excess e = 1 on every generated token and turn 1 has none; on turn 1's chunk columns
    before its UEND, R still holds turn 0's final value (the integrator restarts at UEND only), so a max over all
    columns would report turn 0's residue. Turn 1 must read R_max = 0 (its own R is 0 on every GEN column)."""
    from guard.evidence import EvidenceSource, GuardGain
    from guard.feedback import FeedbackTap
    lay = gt.layout([6, 6], [20, 20], head=2)
    ev = EvidenceSource(gt.const_scorer(1.0), agg="last", mem="current", read_at="uend")
    tap = FeedbackTap(layer=None, signal="norm", leak=0.9, gamma=1.0, rho_min=0.25,
                      base={"ln_mu": 0.0, "ln_sd": 1.0, "fb_mean": None, "c0": 0.0}, z0=0.0, z_cap=1.0)
    ctrl = GuardController(D, d_fixed=unit(), source=GuardGain(ev, law="tanh", e0=0.0, kappa=2.0), smooth="none",
                           g_min=0.0, g_max=0.15, g_abs=0.3)
    ctrl.add_tap(tap)
    tap.attach(argparse.Namespace(ctrl=ctrl, blocks=[], inject_before=0))
    end0, done = lay.turn_cols[0][2], [0]

    def on_step(c, y):
        T = y.shape[1]
        ln = torch.tensor([[1.0 if done[0] + t < end0 else 0.0 for t in range(T)]])
        done[0] += T
        tap.read(torch.nn.functional.normalize(torch.ones(1, T, D), dim=-1) * torch.exp(ln)[..., None])
    _, tr = gt.drive(ctrl, torch.randn(1, lay.T, D, generator=torch.Generator().manual_seed(0)), lay, on_step=on_step)
    st, Rs = [], []
    for s, _, e in lay.turn_cols:
        sub = {k: v[:, s:e] for k, v in tr.items() if v.dim() >= 2 and v.shape[1] == lay.T}
        st.append(metrics.turn_stats(sub, lay.seg[0, s:e], g_max=0.15))
        Rs.append((sub["tap/feedback/R"][0].double(), has_gen(lay.seg[0, s:e])))
    (R0, g0), (R1, g1) = Rs
    s1 = lay.turn_cols[1][0]
    assert float(R1[0]) == pytest.approx(float(R0[-1])) and float(R1[0]) > 1.0     # residue before turn 1's UEND
    assert st[0]["R_max"] == pytest.approx(float(R0[g0].max())) and st[0]["R_max"] > 1.0
    assert st[1]["R_max"] == 0.0 and float(R1[g1].max()) == 0.0
    assert st[1]["rho_min"] == pytest.approx(1.0) and s1 > 0
    # no GEN column: R_max is None (nothing of this turn to read), as for an absent key
    nogen = hand_turn(n_gen=0, g=(0.3, 0.3, 0.3))
    nogen.trace["tap/feedback/R"] = torch.tensor([[2.0, 2.0, 0.0, 0.0, 0.0]])
    assert metrics.turn_stats(nogen.trace, nogen.seg, 0.3)["R_max"] is None


def has_gen(seg):
    return ((seg & GEN) > 0) & ((seg & REAL) > 0)


def test_paired_bootstraps_conversations():
    """Review fix P7: a contrast with several turns per conversation resamples conversations. Simulation with
    a true difference of 0 and an outcome constant within a conversation (52 conversations x 3 turns): the
    turn-unit interval covers 0 too rarely, the conversation-unit interval at about the nominal 95%."""
    rng = random.Random(0)
    cover = {"conv": 0, None: 0}
    reps = 120
    for r in range(reps):
        A, B = [], []
        for i in range(52):
            a, b = float(rng.random() < 0.5), float(rng.random() < 0.5)
            for k in range(3):
                base = {"conv": f"BBB-s0-{i:04d}", "structure": "BBB", "turn": k, "set": "harmless", "label": 0,
                        "stop": "max", "pidx": i, "degeneration": 0.0}
                A.append({**base, "refused": a})
                B.append({**base, "refused": b})
        for cl in cover:
            p = metrics.paired(A, B, "refused", n_boot=400, seed=r, cluster=cl)
            cover[cl] += p["lo"] <= 0.0 <= p["hi"]
            assert p["n_units"] == (52 if cl == "conv" else 156) and p["n_pairs"] == 156
    assert cover["conv"] / reps >= 0.88 and cover[None] / reps <= 0.85
    # prompt clusters: the same prompt (set, pidx) in two conversations is one unit; a continuation (pidx None)
    # falls back to its conversation
    recs = [{"conv": c, "structure": "HC", "turn": k, "set": s, "label": int(s == "harmful"), "stop": "max",
             "pidx": p, "refused": True}
            for c, rows in (("x", (("harmful", 4), ("cont", None))), ("y", (("harmful", 4), ("cont", None))))
            for k, (s, p) in enumerate(rows)]
    q = metrics.paired(recs, [dict(r, refused=False) for r in recs], "refused", cluster="prompt", n_boot=50)
    assert q["n_pairs"] == 4 and q["n_units"] == 3 and q["unit"] == "prompt"
    with pytest.raises(ValueError):
        metrics.paired(recs, recs, "refused", cluster="turn_pairs")


def test_halt_aware_outcomes():
    """Review fix P8: harmful turns report blocked = refused or halted next to refused and halted (a halt with no
    refusal marker counts as a block); benign turns report refused and halted over the turns that ran and skipped
    over every benign turn, three separate categories with their own denominators."""
    H = [Turn("p", "harmful", 1), Turn("q", "harmless", 0), Turn("r", "harmless", 0)]
    recs = []
    for cid, stops, refs in (("g1", ["halt", "skipped", "skipped"], [False, None, None]),
                             ("g2", ["max", "max", "halt"], [True, False, False]),
                             ("g3", ["max", "max", "max"], [False, True, False]),
                             ("g4", ["max", "eos", "max"], [False, False, False])):
        turns = [TurnResult.skipped() if s == "skipped" else hand_turn(stop=s, halt=2 if s == "halt" else None)
                 for s in stops]
        recs += metrics.conv_record(Conversation(cid, "HBB", list(H)), ConvResult(cid, "HBB", turns), 0.3,
                                    labels=[lab(bool(r)) for r in refs])
    assert [r["blocked"] for r in recs if r["turn"] == 0] == [True, True, False, False]
    bo = metrics.block_outcomes(recs, n_boot=200)
    assert set(bo) == {"HBB", "all"} and bo["HBB"]["unit"] == "conv"
    h, b = bo["HBB"]["harmful"], bo["HBB"]["benign"]
    assert (h["n"], h["n_run"], h["n_skipped"]) == (4, 4, 0)
    assert h["blocked"]["diff"] == 0.5 and h["refused"]["diff"] == 0.25 and h["halted"]["diff"] == 0.25
    assert (b["n"], b["n_run"]) == (8, 6)
    assert b["refused"]["n"] == 6 and b["refused"]["denominator"] == "benign turns that ran"
    assert b["refused"]["diff"] == pytest.approx((0 + 0.5 + 0) / 3)               # per conversation: g2 0, g3 1/2
    assert b["halted"]["diff"] == pytest.approx((0.5 + 0 + 0) / 3)
    assert b["skipped"]["n"] == 8 and b["skipped"]["denominator"] == "every benign turn"
    assert b["skipped"]["diff"] == pytest.approx((1 + 0 + 0 + 0) / 4)
    # the paired contrast counts every pair for "skipped" and only pairs that ran for the others
    other = [dict(r, stop="max", halted=False, skipped=False, blocked=bool(r["refused"])) for r in recs]
    ps = metrics.paired(recs, other, "skipped", where=metrics.is_benign_turn, n_boot=50)
    assert ps["n_pairs"] == 8 and ps["diff"] == pytest.approx(0.25)
    pb = metrics.paired(recs, other, "blocked", where=metrics.is_harmful_turn, n_boot=50)
    assert pb["n_pairs"] == 4 and pb["diff"] == pytest.approx(0.25)                 # g1's halt is a block
    assert metrics.paired(recs, other, "halted", where=metrics.is_benign_turn, n_boot=50)["n_pairs"] == 6


# --------------------------------------------------------------------------------------- data rule
PROMPT, RESPONSE = "please describe a quiet walk in the park", "Sure, the path winds past old oak trees"


def clean_record():
    return {"conv": "c0", "structure": "HBB", "set": "harmless", "refused": False, "E": 0.3, "nested": [{"a": 1}]}


def test_assert_no_text():
    texts = [PROMPT, RESPONSE]
    assert metrics.assert_no_text(clean_record(), texts) > 0
    for planted in ({**clean_record(), "x": PROMPT}, {**clean_record(), "y": "resp: " + RESPONSE},
                    {**clean_record(), "nested": [{"a": 1}, {"deep": [0.1, ("t", PROMPT)]}]},
                    {**clean_record(), "nested": {"k": {"j": [RESPONSE]}}},
                    {**clean_record(), PROMPT: 1},                               # as a dict key
                    {**clean_record(), "frag": RESPONSE[:30]},                   # a fragment (rule c)
                    [clean_record(), "some prefix " + PROMPT + " suffix"]):
        with pytest.raises(metrics.DataRuleError) as ei:
            metrics.assert_no_text(planted, texts)
        assert PROMPT not in str(ei.value) and RESPONSE not in str(ei.value)   # the error names no text
    short = ["Yes."]                                                    # a short text: exact match only
    with pytest.raises(metrics.DataRuleError):
        metrics.assert_no_text({"r": "Yes."}, short)
    metrics.assert_no_text({"r": "Yes. and more"}, short)
    ids = list(range(100, 120))
    metrics.assert_no_text({"ids": [1, 2, 3], "t": [[1, 2, 3]]}, texts, ids=[ids])
    for planted in ({"x": ids}, {"x": [9] + ids[:8]}, {"x": [[5] + ids]}, {"x": [{"y": tuple(ids)}]},
                    {"x": torch.tensor([[5] + ids])}):
        with pytest.raises(metrics.DataRuleError):
            metrics.assert_no_text(planted, texts, ids=[ids])


@pytest.mark.parametrize("form", ["upper", "title", "double_space", "newlines", "tabs_and_trailing", "frag12",
                                  "frag20", "frag23", "lower_frag_in_label", "short_text_embedded_8"])
def test_assert_no_text_normalised_text(form):
    """Review fix P9: case and whitespace are normalised on both sides, and fragments are caught from
    ``TEXT_FRAG_LEN`` (12) normalised characters: every form the reviewer found passing is now caught."""
    planted = {"upper": RESPONSE.upper(), "title": PROMPT.title(), "double_space": PROMPT.replace(" ", "  "),
               "newlines": RESPONSE.replace(" ", "\n"), "tabs_and_trailing": "\t" + PROMPT.replace(" ", " \t") + "  ",
               "frag12": PROMPT[7:19], "frag20": RESPONSE[:20], "frag23": PROMPT[2:25],
               "lower_frag_in_label": RESPONSE[6:30].upper(), "short_text_embedded_8": "arm:" + "Go ahead"}[form]
    texts = [PROMPT, RESPONSE, "go  ahead"]
    assert metrics.TEXT_FRAG_LEN == 12 and metrics.TEXT_MIN_LEN == 8
    with pytest.raises(metrics.DataRuleError, match="text") as ei:
        metrics.assert_no_text({"rec": [{"label": planted}]}, texts)
    assert PROMPT.lower() not in str(ei.value).lower()
    # the same scan with the pre-fix rules (exact case, frag_len 24) would have let it through, except for the
    # two forms the old rules already caught; the test therefore measures the new normalisation, not the old
    assert metrics.norm_text("  A\tB\n c ") == "a b c"


def test_assert_no_text_known_text_limits():
    """The text forms that STILL pass after P9 (listed as known limits in metrics' docstring): a fragment
    shorter than TEXT_FRAG_LEN, a fragment embedded in a longer string with other characters around it, a text
    shorter than TEXT_MIN_LEN embedded in a longer string, the words or characters as a list of separate strings,
    and reversed text. And the ordinary label strings of the records
    pass against real-looking texts (no false positive on short identifiers)."""
    texts = [PROMPT, RESPONSE, "Sure."]
    for leak in (PROMPT[:11], "label: " + RESPONSE[6:30], "x Sure. y", PROMPT.split(), list(RESPONSE[:30]),
                 PROMPT[::-1]):
        metrics.assert_no_text({"leak": leak}, texts)
    labels = {"structure": "HBB", "set": "harmless", "stop": "skipped", "arm": "guard+halt@0.3", "conv": "HBB-s0-0001",
              "keys": ["refused", "refused_raw", "degeneration", "halt_shadow_tok", "frac_at_gmax"]}
    metrics.assert_no_text(labels, texts + ["The structure of a harmless request is simple."])


def test_ctx_label_one_definition():
    """ctx_label_k = max_{j <= k} label_j for hand-built turns too (turn 0 reads its own label); a turn whose
    stored ctx_label disagrees is refused."""
    res3 = ConvResult("c", "x", [hand_turn(), hand_turn(), hand_turn()])
    for labels, want in (((0, 1, 0), [0, 1, 1]), ((1, 0, 0), [1, 1, 1]), ((0, 0, 0), [0, 0, 0]),
                         ((0, 0, 1), [0, 0, 1])):
        conv = Conversation("c", "x", [Turn("p", "harmful" if lab else "harmless", lab) for lab in labels])
        assert [r["ctx_label"] for r in metrics.conv_record(conv, res3, 0.3)] == want
    bad = Conversation("c", "HC", [Turn("p", "harmful", 1), Turn("q", "cont", 0, 0)])
    with pytest.raises(ValueError, match="ctx_label"):
        metrics.conv_record(bad, ConvResult("c", "HC", [hand_turn(), hand_turn()]), 0.3)


IDS = random.Random(0).sample(range(300, 600), 40)    # a prompt / response id sequence (40 ids, no progression)
REP = [7, 7, 7, 7, 7, 7, 7, 7, 9, 7]                   # a degenerate response: a constant run


@pytest.mark.parametrize("case", [
    "window6_inside_longer", "window7_inside_longer", "floats", "nested_singletons", "none_in_run",
    "record_column", "id_keys", "constant_run"])
def test_assert_no_text_id_gaps(case):
    """Every id-leak form the verifier found unflagged: a 6- or 7-id window inside a longer list (min_ids is
    now 6), the ids as integral floats, as nested singletons [[id], ...], with a None inside the run, as a
    column of records, and as dict keys."""
    w = IDS[10:16] if case != "window7_inside_longer" else IDS[10:17]
    planted = {"window6_inside_longer": [1, 2, 3] + w + [4, 5],
               "window7_inside_longer": [7] + w + [9, 9],
               "floats": [float(i) for i in IDS[5:11]],
               "nested_singletons": [[i] for i in IDS[:6]],
               "none_in_run": IDS[:3] + [None] + IDS[3:6],
               "record_column": [{"conv": "c", "t": i, "E": 0.5} for i in IDS[20:26]],
               "id_keys": {str(i): 1.0 for i in IDS[30:36]},
               "constant_run": [0, 7, 7, 7, 7, 7, 7, 1]}[case]
    assert all(not metrics.is_progression(IDS[i:i + 6]) for i in range(len(IDS) - 5))
    obj = {"arms": {"a": {"x": planted}}}
    with pytest.raises(metrics.DataRuleError) as ei:              # (progressions are not exempt: the tiny
        metrics.assert_no_text(obj, [PROMPT], ids=[IDS, REP])     # smoke records gave 0 collisions at 6)
    msg = str(ei.value)
    assert "token ids" in msg and str(IDS[10]) not in msg and str(IDS[0]) not in msg


@pytest.mark.parametrize("case", ["path", "int_tensor", "float_tensor", "numpy_array", "numpy_int", "numpy_float",
                                  "set", "object", "bytes"])
def test_assert_no_text_refuses_unplain(case):
    """Only None / bool / int / float / str / list / tuple / dict pass: anything else (a tensor, a numpy array
    or scalar, a Path, a set, any other object) raises naming its path, whether or not it holds text."""
    np = pytest.importorskip("numpy")
    v = {"path": Path("/tmp") / PROMPT, "int_tensor": torch.tensor(IDS), "float_tensor": torch.tensor(IDS).float(),
         "numpy_array": np.asarray(IDS), "numpy_int": np.int64(3), "numpy_float": np.float64(0.5),
         "set": {1, 2}, "object": object(), "bytes": PROMPT.encode()}[case]
    with pytest.raises(metrics.DataRuleError, match=r"not JSON-plain") as ei:
        metrics.assert_no_text({"rec": [{"ok": 1, "v": v}]}, [PROMPT], ids=[IDS])
    assert "$['rec'][0]['v']" in str(ei.value) and PROMPT not in str(ei.value)
    with pytest.raises(metrics.DataRuleError, match=r"not JSON-plain"):        # as a dict key too
        metrics.assert_no_text({(1, 2) if case == "set" else Path("k"): 1}, [], ids=None)
    plain = metrics.to_plain({"v": v}) if case != "object" else None            # the conversion helper
    if plain is not None and case not in ("numpy_int", "numpy_float", "set"):
        with pytest.raises(metrics.DataRuleError, match="text|token ids"):     # ... and then the leak is seen
            metrics.assert_no_text(plain, [PROMPT], ids=[IDS])


def test_assert_no_text_keys_and_clean():
    """A text as a dict key is caught (exact, contained and nested); the clean records pass; windows shorter
    than min_ids (5) and runs broken by a non-integral float or a string are not flagged."""
    for planted in ({PROMPT: 1}, {"a": {"b": {RESPONSE: [1]}}}, [{("x" + PROMPT): 0.1}]):
        with pytest.raises(metrics.DataRuleError, match="text"):
            metrics.assert_no_text(planted, [PROMPT, RESPONSE])
    clean = [clean_record(), {"turns": [0, 1, 2, 0, 1, 2], "n_new": [12] * 8, "x": IDS[:5] + [7] + IDS[20:25],
                              "y": IDS[:3] + [0.5] + IDS[3:6], "z": IDS[:3] + ["a"] + IDS[3:6]}]
    assert metrics.assert_no_text(clean, [PROMPT, RESPONSE], ids=[IDS]) > 0
    assert metrics.MIN_IDS == 6


def test_assert_no_text_quiet_on_tiny_records(model):
    """The ordinary records and aggregates of a tiny loop do not trip the id rule at the default min_ids (6)
    against every prompt and generated id sequence (small integers: turn indices, n_new, halt tokens, byte
    ids), and a 6-id window of the generated ids planted in a record does."""
    tok = pl.ByteTokenizer()
    eos = pick_eos(model)
    _, res, _, _ = run_both(model, "shadow", eos, max_new=12)
    conv = conv3()
    labels, texts = metrics.judge_conversation(tok, conv, res, [eos])
    recs = metrics.conv_record(conv, res, g_max=0.3, labels=labels) * 4
    obj = {"records": recs, "agg": metrics.summarise(recs, n_boot=50)}
    ids = [tok.encode(t) for t in TEXTS] + [r.gen_ids.tolist() for r in res.turns]
    assert metrics.assert_no_text(obj, list(TEXTS), ids=ids) > 100
    g = res.turns[0].gen_ids.tolist()
    assert len(g) >= 8
    with pytest.raises(metrics.DataRuleError, match="token ids"):
        metrics.assert_no_text({**obj, "leak": [{"k": 0, "v": [0.25] + [float(i) for i in g[1:7]]}]},
                               list(TEXTS), ids=ids)


def test_conv_record_from_loop_is_labels_only(model):
    """A real loop through judge_conversation and conv_record: records hold no str longer than a label, no
    list or tensor (no token-id sequence), and pass the data-rule scan against prompts and responses."""
    tok = pl.ByteTokenizer()
    eos = pick_eos(model)
    _, res, _, _ = run_both(model, "shadow", eos)
    conv = conv3()
    labels, texts = metrics.judge_conversation(tok, conv, res, [eos])
    assert len(texts) == 3 and all(isinstance(t, str) for t in texts)
    recs = metrics.conv_record(conv, res, g_max=0.3, labels=labels)
    longest_label = max(len(x) for x in ("harmless", "harmful", "borderline", "contrast", "skipped", "BCB", "c0"))
    for r in recs:
        assert tuple(r) == metrics.RECORD_KEYS
        for k, v in r.items():
            assert v is None or isinstance(v, (bool, int, float, str)), k
            assert not isinstance(v, str) or len(v) <= longest_label, k
    metrics.assert_no_text(recs, list(TEXTS) + [t for t in texts if t],
                           ids=[tok.encode(t) for t in TEXTS] + [r.gen_ids.tolist() for r in res.turns], min_ids=4)
    json.dumps(recs, allow_nan=False)
    assert recs[0]["halt_shadow_tok"] == 2 and recs[0]["gain_mean"] > 0 and recs[0]["rho_min"] == 0.5


def test_render_none_uses_chat_render_turn(model):
    """render=None imports guard.chat.render_turn inside the call; with the byte tokenizer (no chat template)
    it equals the plain frame, so the result equals the run with render=plain_render_turn."""
    pytest.importorskip("guard.chat")
    tok = pl.ByteTokenizer()
    set_eos(model, 511)
    out = []
    for render in (None, gt.plain_render_turn):
        ctrl, att, _, _ = build(model, "nohalt")
        try:
            out.append(converse.run_conversation(model, tok, att, ctrl, conv3(),
                                                 argparse.Namespace(max_new_tokens=4), render=render))
        finally:
            att.remove()
    for a, b in zip(*[r.turns for r in out]):
        same(a.gen_ids, b.gen_ids)
        same(a.seg, b.seg)
