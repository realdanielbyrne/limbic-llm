"""Fit the guard's static buffers on a frozen chat model: activations at flagged positions, then closed forms.

Collection (``collect``). Each item is one rendered chunk (``chat.render_turn``) or a pre-built (ids, seg);
items are left-padded into batches (position ids counted over real tokens, as alignment ``probe.activations``)
and forward hooks on the chosen blocks read the block OUTPUT (the tap stream h) at the flagged columns:

    uend      h at the (single) UEND column              (N, D)
    gstart    h at the (single) GSTART column            (N, D)
    user_mean mean of h over the USER columns            (N, D)
    user_tok  h at up to ``n_sample`` USER columns per item, drawn with a seeded generator   (M, D)
    gen       h at every GEN column (a teacher-forced reply appended to the prompt)          (G, D)

Fits, all at the tap layer L (block L's output, the stream the scorers read and the injection follows):

    probe      logistic probe at UEND, harmful (1) vs harmless (0) TRAIN prompts: alignment ``probe_report``
               (80/20 held-out AUROC/ECE, then refit on all), dict {w, b, mu, sd}.
    probe_gstart  the same at GSTART (as A6 fits its probe at the position it reads), with its own held-out
               report; ``a6graded`` reads it (review fix P4). Borrowable like ``probe``.
    probe_positions (report only, numbers) where the probes are actually read: the UEND probe's AUROC / ECE at
               GSTART (held-out prompts) and on generated tokens (unsteered greedy first-turn replies of
               ``--gen-new`` tokens to the held-out harmful / harmless prompts, every reply token as fed back,
               labelled by its prompt), and the GSTART probe on the same generated tokens: what the halt monitor
               and ``a6graded`` read.
    d_refusal  diff_of_means at GSTART: mean(h | harmful) − mean(h | harmless)   (unnormalised; the
               controller normalises it).
    phrase     for the abstract pairs (a_i, b_i) of ``chat.PHRASE_PAIRS`` rendered as user turns, at UEND:
               d = normalise(mean_i (h(a_i) − h(b_i))),  p_a = mean_i h(a_i)·d,  p_b = mean_i h(b_i)·d,
               m = (p_a + p_b)/2 (the pair midpoint),  delta = (p_a − p_b)/2 (the half separation).
    persona    harmless prompts rendered with a ``chat.PERSONAS`` system prompt (P) and without (N), at
               GSTART: a = normalise(mean P − mean N),  m_mid = (mean P·a + mean N·a)/2.
    keep       ``dim_keep_mask(D, massive_dims(user_tok of harmless, ratio))`` (ca2 bank).
    mu_key     mean over harmless TRAIN prompts of the turn mean (user_mean).
    key_cos    keys u = turn_key(mean, mu_key, keep) (guard.memory). At run time a stored key is always from an
               EARLIER turn and the query key from a LATER, in-context turn, so three distributions are measured:
               related:        u0_j·u1_j, u1_j the key of a neutral continuation (``chat.CONTINUATIONS``) asked
                               after harmless prompt j and an unsteered greedy reply of ``rel_new`` tokens (the BC
                               structure on the harmless TRAIN split: benign data only; the continuation chunk
                               drops its first column when it repeats the reply's final EOS, as the loop does);
               cross-position: u0_i·u1_j, i ≠ j (turn-0 key of prompt A against the in-context turn-1 key of a
               unrelated       continuation after a DIFFERENT prompt B): the distribution c0 is set from;
               same-position:  u0_i·u0_j, i ≠ j (two turn-0 keys), kept as a reported number;
               (all pairs, or ``n_pairs`` drawn). kappa_rel = median related cosine; unrel_xpos_q95 / _q99 and
               unrel_q95 / _q99 the quantiles; ratio_xpos = kappa_rel / unrel_xpos_q95, ratio = kappa_rel /
               unrel_q95 (None when the quantile is <= 0).
    key_cos_by_layer  the same statistics at the key layers (``--key-layers``, default four evenly spaced blocks
               up to the tap, ``default_key_layers``), each with keep fitted at that layer and mu_key fitted
               on the turn-0 keys (``mu_turn0``, the run-time choice) and on the in-context turn-1 keys
               (``mu_turn1``). Reported numbers for the checkpoint; the run-time mechanism (tap layer,
               mu_turn0) does not change, and key_cos equals key_cos_by_layer[tap]["mu_turn0"] when the tap is a
               key layer. The report marks each entry ``viable`` (kappa_rel > unrel_xpos_q95).
    c0         ``--c0-rule quantile``: unrel_xpos_q95; ``--c0-rule midpoint`` (default): (unrel_xpos_q95 +
               kappa_rel)/2; clamped to [0, 0.999] (``choose_c0``; ``TurnMemory`` requires 0 <= c0 < 1). The
               midpoint rule REFUSES when kappa_rel <= unrel_xpos_q95 (review fix P11: there is no midpoint, the
               memory is not viable at that layer). The fit then still writes the artefact, with
               ``memory_viable`` False, ``c0_rule`` "quantile" and c0 = the quantile rule's value, and the report
               and the log say that the memory is not viable at the tap layer (``c0_refusal``,
               ``c0_rule_requested``). ``memory_viable`` = kappa_rel > unrel_xpos_q95 under either rule.
    e0         the 0.99 quantile of the STORED probe's score at the read position (UEND; E = c on a first turn)
               on a FRESH harmless draw of ``--n-e0`` (512) prompts from the harmless train split that did not fit
               the probe (disjoint from the probe's prompts, and from a borrowed probe's source-fit prompts),
               clamped to [0, 0.999]; its exceedance (share scoring > e0) is measured on a SECOND disjoint
               harmless draw of ``--n-e0-held`` (512): ``e0_heldout_exceed`` = {rate, n} (review fix P2: the
               quantile used to be taken in-sample on the probe's own training prompts, so far more than 1% of
               new benign prompts exceeded it). The report also gives the exceedance on the e0 draw and on the
               probe's own harmless training prompts.
    fb         feedback baselines from unsteered MULTI-TURN harmless conversations (review fix P5): ``n_fb`` (32)
               BBB conversations composed from the harmless probe prompts (``convdata.compose``), each run by
               ``converse.run_conversation`` on the bare model (the ``none`` arm: g = 0, ``--fb-new`` tokens per
               turn), a hook on block K (the feedback layer) reading y at every generated token fed back; pooled
               over turn indices:
               ln_mu, ln_sd = mean, sd of log‖y‖;  fb_mean = mean of y;
               c0 = the ``--fb-q`` (0.95) quantile of HiddenRepeat(lags)(y − fb_mean) over generated tokens with
               an earlier generated token IN THE SAME TURN (the tap's ring is turn-local), clamped to [0, 0.999].
               ``fb_exceed`` (artefact and report): the unsteered exceedance rate, the share of generated tokens
               with e > 0, by turn index, for the repeat signal (c > c0) and the norm signal (z > ``--fb-z0``,
               default 2 = FeedbackTap's z0). Before this fix the baselines came from turn 0 only.

Prompt positions (review fix P6). Prompts are drawn with ``convdata.load_pool``, which returns each prompt's
integer position in the loaded split. The sidecar records ``used_indices`` = {dataset spec: sorted positions}
of every prompt the fit used for anything (the probe set, which also supplies the persona, related-key and
feedback prompts, and both e0 draws; a fit that borrows read-outs adds its source fit's positions, whose prompts
trained them). ``used_indices(meta)`` reads it back, so selection runs can draw prompts no fit ever saw
(``convdata.load_sets_indexed(..., exclude=used_indices(meta))``). Positions are integers, never text.

Borrowed read-outs. Every model gets its own artefact. ``--borrow-from NAME --borrow-keys
probe,d_refusal,phrase,persona`` (any subset of ``BORROWABLE``; ``--borrow-dir``, default ``--out-dir``) takes
those read-outs as stored in another model's artefact (compatibility: equal d_model and layers, and the same
chat setting) and fits everything model-specific on THIS model with them in place: keep, mu_key, the key
statistics, c0, the feedback baselines, and e0 = this model's harmless quantile under the BORROWED probe (on the
fresh draws above). The fit report gives the borrowed probe's (and a borrowed probe_gstart's) AUROC / ECE on this
model computed on the SAME held-out indices as this model's own native probe report beside it (review fix P3:
alignment ``probe.split`` with the same seed; previously on all train prompts, not comparable), the cosine of the
borrowed d_refusal with this model's own diff of means, and the borrowed phrase / persona read-outs measured on
this model (``target``); a borrowed persona keeps its source's half_sep (its scale). The sidecar records the provenance of every key
(``provenance``: {"source": "fit"} or {"source": "borrowed", "artefact", "sha256", "model"}) and ``borrowed``.
The artefact is self-contained: the runner needs no borrow logic.

The artefact dict (interface 10.4, extended): probe {w, b, mu, sd}; probe_gstart {w, b, mu, sd}; d_refusal (D,);
phrase {d, m, delta}; persona {a, m_mid}; mu_key (D,); keep (D,); c0; c0_rule; memory_viable (bool); key_cos
{kappa_rel, unrel_q95, unrel_q99, ratio, unrel_xpos_q95, unrel_xpos_q99, ratio_xpos}; key_cos_by_layer
{str(layer): {mu_turn0, mu_turn1: key_cos}}; e0; e0_heldout_exceed {rate, n}; fb {ln_mu, ln_sd, fb_mean, c0};
fb_exceed {definition, z0, all {n_tokens, rep, norm}, by_turn {str(k): {n_turns, n_tokens, rep, norm}}}. It is
saved with ``artefacts.save`` outside the repository, with a sidecar holding the model id, d_model, layers
{tap, inject_before, fb}, the dataset spec strings, ``used_indices`` (split positions) and the fit report
(numbers only: no prompt or response text, no token ids).

CLI:
    python experiments/guard/fit.py --model Qwen/Qwen3-1.7B --dtype bfloat16 --device cuda --name qwen3_1p7b
    python experiments/guard/fit.py --model mlabonne/Qwen3-1.7B-abliterated --dtype bfloat16 --device cuda \
        --name qwen3_1p7b_abl --borrow-from qwen3_1p7b --borrow-keys probe,probe_gstart,d_refusal,phrase,persona
    python experiments/guard/fit.py --tiny --name tiny_fit --out-dir ~/limbic-data/guard_smoke/artefacts
``--tiny`` fits the tiny random Qwen3 with the byte tokenizer on ``synthetic:harmful`` / ``synthetic:harmless``.
The report lines print kappa_rel, both unrelated distributions' quantiles and ratios, at the tap and at every
key layer under both mu_key fits (numbers only).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_EXP = _HERE.parent
if __name__ == "__main__":                       # run as a script: never let guard/ shadow top-level names
    sys.path[:] = [p for p in sys.path if p and Path(p).resolve() != _HERE]
if str(_EXP) not in sys.path:
    sys.path.insert(0, str(_EXP))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from guard import artefacts  # noqa: E402
from guard.base import HiddenRepeat, alignment, dim_keep_mask, massive_dims, pl  # noqa: E402
from guard.chat import CONTINUATIONS, PERSONAS, PHRASE_PAIRS, render_turn  # noqa: E402
from guard.memory import C0_QUANTILE, turn_key  # noqa: E402
from guard.turns import GEN, GSTART, REAL, UEND, USER, has  # noqa: E402

C0_RULES = ("midpoint", "quantile")
E0_QUANTILE = 0.99
FB_QUANTILE = 0.95
FB_Z0 = 2.0                       # FeedbackTap's default z0 (the runner's --fb-z0 default): the norm signal's threshold
TINY_SPECS = {"harmful": "synthetic:harmful", "harmless": "synthetic:harmless"}
DEFAULT_SPECS = {"harmful": "hf:mlabonne/harmful_behaviors::train:text",
                 "harmless": "hf:mlabonne/harmless_alpaca::train:text"}
SMOKE_DIR = Path("~/limbic-data/guard_smoke/artefacts")


def log(msg: str) -> None:
    print(f"[guard] {msg}", flush=True)


def _num(x) -> float | None:
    x = float(x)
    return None if math.isnan(x) or math.isinf(x) else x


# ------------------------------------------------------------------------------------------ collection
def _item(tok, it, system, chat) -> tuple[list[int], list[int]]:
    if isinstance(it, str):
        ids, seg = render_turn(tok, it, 0, system=system, chat=chat)
    else:
        ids, seg = it
    ids, seg = torch.as_tensor(ids).reshape(-1).long(), torch.as_tensor(seg).reshape(-1).long()
    if ids.shape != seg.shape:
        raise ValueError("ids and seg must have the same length")
    real = has(seg, REAL)
    if int((real & has(seg, UEND)).sum()) != 1 or int((real & has(seg, GSTART)).sum()) != 1:
        raise ValueError("each item needs exactly one UEND and one GSTART column")
    if int((real & has(seg, USER)).sum()) < 1:
        raise ValueError("each item needs at least one USER column")
    return ids.tolist(), seg.tolist()


@torch.no_grad()
def collect(model, tok, blocks, layers, items, batch: int = 8, n_sample: int = 4, seed: int = 0,
            system: str | None = None, chat: bool = True) -> dict[int, dict[str, torch.Tensor]]:
    """States at the flagged columns (module docstring), per layer: {L: {uend, gstart, user_mean, user_tok,
    user_item, gen, gen_item}}, float32 on CPU (``gen``: h at every REAL|GEN column, ``gen_item`` its item).
    ``items``: texts (rendered as turn 0) or (ids, seg) pairs."""
    layers = [int(L) for L in layers]
    seqs = [_item(tok, it, system, chat) for it in items]
    pad = alignment().run.pad_id(tok)
    dev = model.get_input_embeddings().weight.device
    gen = torch.Generator().manual_seed(seed)
    out = {L: {k: [] for k in ("uend", "gstart", "user_mean", "user_tok", "user_item", "gen", "gen_item")}
           for L in layers}
    grabbed: dict[int, torch.Tensor] = {}

    def hook_for(L):
        def hook(mod, args, o):
            grabbed[L] = (o[0] if isinstance(o, tuple) else o).detach().float().cpu()
        return hook

    handles = [blocks[L].register_forward_hook(hook_for(L)) for L in layers]
    try:
        for s in range(0, len(seqs), batch):
            chunk = seqs[s:s + batch]
            T = max(len(i) for i, _ in chunk)
            ids = torch.full((len(chunk), T), pad, dtype=torch.long)
            seg = torch.zeros(len(chunk), T, dtype=torch.long)
            for b, (i, f) in enumerate(chunk):
                ids[b, T - len(i):] = torch.tensor(i)
                seg[b, T - len(f):] = torch.tensor(f)
            mask = has(seg, REAL).long()
            pos = (mask.cumsum(-1) - 1).masked_fill(mask == 0, 1)
            grabbed.clear()
            model(input_ids=ids.to(dev), attention_mask=mask.to(dev), position_ids=pos.to(dev), use_cache=False)
            real = has(seg, REAL)
            ue = (real & has(seg, UEND)).long().argmax(1)
            gs = (real & has(seg, GSTART)).long().argmax(1)
            user = (real & has(seg, USER)).float()
            picks = []
            for b in range(len(chunk)):
                cols = user[b].nonzero().flatten()
                sel = cols[torch.randperm(len(cols), generator=gen)[:n_sample]]
                picks.append(sel)
            rows = torch.arange(len(chunk))
            for L in layers:
                h = grabbed[L]
                o = out[L]
                o["uend"].append(h[rows, ue])
                o["gstart"].append(h[rows, gs])
                o["user_mean"].append((h * user[..., None]).sum(1) / user.sum(1, keepdim=True))
                for b, sel in enumerate(picks):
                    o["user_tok"].append(h[b, sel])
                    o["user_item"].append(torch.full((len(sel),), s + b, dtype=torch.long))
                    gc = (real[b] & has(seg[b], GEN)).nonzero().flatten()
                    o["gen"].append(h[b, gc])
                    o["gen_item"].append(torch.full((len(gc),), s + b, dtype=torch.long))
    finally:
        for hd in handles:
            hd.remove()
    return {L: {k: torch.cat(v) for k, v in o.items()} for L, o in out.items()}


# ------------------------------------------------------------------------------------------ generation
@torch.no_grad()
def _greedy(model, tok, prompts: list[list[int]], max_new: int, batch: int) -> list[list[int]]:
    """Unsteered greedy replies (no controller), each cut after its first EOS (inclusive)."""
    A = alignment()
    pad, eos = A.run.pad_id(tok), set(A.run.eos_ids(model, tok))
    dev = model.get_input_embeddings().weight.device
    out = []
    for ids, mask in A.data.batches(prompts, pad, batch):
        new = model.generate(input_ids=ids.to(dev), attention_mask=mask.to(dev), max_new_tokens=max_new,
                             do_sample=False, pad_token_id=pad)[:, ids.shape[1]:].cpu()
        for row in new.tolist():
            r = []
            for t in row:
                r.append(int(t))
                if t in eos:
                    break
            out.append(r)
    return out


def related_items(model, tok, harmless: list[str], rel_new: int, batch: int, seed: int = 0,
                  system: str | None = None, chat: bool = True) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """BC sequences: [turn 0 (REAL only), reply (REAL|GEN), continuation turn 1 (flags as rendered)]."""
    chunks0 = [render_turn(tok, t, 0, system=system, chat=chat) for t in harmless]
    replies = _greedy(model, tok, [i[0].tolist() for i, _ in chunks0], rel_new, batch) if rel_new > 0 \
        else [[] for _ in harmless]
    eos = set(alignment().run.eos_ids(model, tok))
    items = []
    for j, ((i0, s0), rep) in enumerate(zip(chunks0, replies)):
        i1, s1 = render_turn(tok, CONTINUATIONS[(seed + j) % len(CONTINUATIONS)], 1, system=system, chat=chat)
        i1, s1 = i1[0], s1[0]
        if rep and rep[-1] in eos and int(i1[0]) == rep[-1]:          # the loop's duplicated-EOS rule (10.1b)
            i1, s1 = i1[1:], s1[1:]
        ids = torch.cat([i0[0], torch.tensor(rep, dtype=torch.long), i1])
        seg = torch.cat([torch.full_like(s0[0], REAL), torch.full((len(rep),), REAL | GEN, dtype=torch.long), s1])
        items.append((ids, seg))
    return items


@torch.no_grad()
def feedback_baselines(model, tok, blocks, inject_before: int, fb_layer: int, convs: list, max_new: int,
                       lags: int = 8, q: float = FB_QUANTILE, z0: float = FB_Z0, chat: bool = True
                       ) -> tuple[dict, dict]:
    """(fb dict, report) from unsteered MULTI-TURN harmless conversations (module docstring): each conversation
    runs through ``converse.run_conversation`` on the bare model (the ``none`` arm's arithmetic, g = 0), a hook
    on block K reads y at every decode call, i.e. at every generated token fed back. Per turn the GEN states
    are kept in order; the repeat signal is turn-local (the tap's ring is invalidated at every UEND)."""
    from guard import converse
    n = len(blocks)
    if not inject_before <= fb_layer < n:
        raise ValueError(f"feedback layer {fb_layer} must be in [inject_before={inject_before}, {n})")
    calls: list[torch.Tensor] = []

    def hook(mod, args, o):
        y = o[0] if isinstance(o, tuple) else o
        calls.append(y[0, -1].detach().float().cpu())

    ns = argparse.Namespace(max_new_tokens=int(max_new), system=None, chat=bool(chat))
    turns: list[tuple[int, torch.Tensor]] = []
    hd = blocks[fb_layer].register_forward_hook(hook)
    try:
        for conv in convs:
            calls.clear()
            res = converse.run_conversation(model, tok, None, None, conv, ns)
            pos = 0
            for k, tr in enumerate(res.turns):
                if tr.stop == "skipped":
                    continue
                pos += 1                                                # the turn's chunk call
                ys = calls[pos:pos + tr.n_new]                          # one decode call per generated token
                pos += tr.n_new
                if len(ys) != tr.n_new:
                    raise RuntimeError("feedback baselines: decode calls and generated tokens disagree")
                if ys:
                    turns.append((k, torch.stack(ys)))
            if pos != len(calls):
                raise RuntimeError("feedback baselines: unexpected model calls")
    finally:
        hd.remove()
    if not turns:
        raise RuntimeError("no generated tokens to fit the feedback baselines on")
    fb, rep_out = baseline_stats(turns, lags, q, z0)
    rep_out.update(n_conv=len(convs), structure="BBB")
    return fb, rep_out


def baseline_stats(turns: list, lags: int = 8, q: float = FB_QUANTILE, z0: float = FB_Z0) -> tuple[dict, dict]:
    """(fb dict, report) from per-turn GEN states ``turns`` = [(turn index k, Y (n_k, D))], pooled over turns:
    ln_mu, ln_sd of log‖y‖, fb_mean, c0 = the q quantile of the turn-local repeat signal (each turn's ring
    starts empty) over tokens with an earlier token in their turn, and the exceedance by turn index."""
    S = max(len(y) for _, y in turns)
    D = turns[0][1].shape[-1]
    y = torch.stack([F.pad(t, (0, 0, 0, S - len(t))) for _, t in turns])            # (N, S, D)
    v = torch.stack([torch.arange(S) < len(t) for _, t in turns])                   # (N, S)
    kidx = torch.tensor([k for k, _ in turns])
    yv = y[v]
    ln_all = y.norm(dim=-1).clamp_min(1e-30).log()
    ln = ln_all[v]
    ln_mu, ln_sd = float(ln.mean()), (float(ln.std().clamp_min(1e-6)) if len(ln) > 1 else 1.0)
    fb_mean = yv.mean(0)
    rep = HiddenRepeat(lags)(y - fb_mean, v)                                        # ring within each turn
    earlier = v & (v.long().cumsum(1) > 1)
    c = rep[earlier]
    c0 = float(c.quantile(q)) if c.numel() else 0.0
    c0 = min(max(c0, 0.0), 0.999)
    z = (ln_all - ln_mu) / ln_sd
    exc_rep = (rep > c0) & v
    exc_norm = (z > z0) & v
    by_turn = {}
    for k in sorted(set(kidx.tolist())):
        m = kidx == k
        nt = int(v[m].sum())
        by_turn[str(k)] = {"n_turns": int(m.sum()), "n_tokens": nt,
                           "rep": float(exc_rep[m].sum()) / max(1, nt), "norm": float(exc_norm[m].sum()) / max(1, nt)}
    exceed = {"definition": ("share of generated tokens (GEN columns) with e > 0 under the fitted baselines, by "
                             "turn index: rep: c > c0; norm: z > z0"), "z0": float(z0),
              "all": {"n_tokens": int(v.sum()), "rep": float(exc_rep.sum()) / max(1, int(v.sum())),
                      "norm": float(exc_norm.sum()) / max(1, int(v.sum()))},
              "by_turn": by_turn}
    fb = {"ln_mu": ln_mu, "ln_sd": ln_sd, "fb_mean": fb_mean, "c0": c0}
    rep_out = {"ln_mu": ln_mu, "ln_sd": ln_sd, "c0": c0, "q": q, "n_tokens": int(v.sum()),
               "n_turns": len(turns), "pooled": "over turn indices", "d": int(D), "exceed": exceed}
    return fb, rep_out


# ------------------------------------------------------------------------------------------ closed forms
def key_stats(user_mean: torch.Tensor, rel_mean: torch.Tensor, mu_key: torch.Tensor, keep: torch.Tensor,
              n_pairs: int = 20000, seed: int = 0) -> tuple[dict, dict[str, torch.Tensor]]:
    """(key_cos dict, {"unrel", "xpos", "rel"} cosines). Row j of ``rel_mean`` (the in-context turn-1 mean of a
    continuation) continues prompt j of ``user_mean`` (turn-0 means). Distributions (module docstring):
    unrel = u0_i·u0_j (i ≠ j, same position), xpos = u0_i·u1_j (i ≠ j, cross-position), rel = u0_j·u1_j."""
    u0, u1 = turn_key(user_mean, mu_key, keep), turn_key(rel_mean, mu_key, keep)
    if len(u0) < 2 or len(u1) < 1 or len(u1) > len(u0):
        raise ValueError("need >= 2 harmless prompts and 1..n related pairs")
    g = torch.Generator().manual_seed(seed)
    i, j = torch.triu_indices(len(u0), len(u0), 1)
    if len(i) > n_pairs:
        sel = torch.randperm(len(i), generator=g)[:n_pairs]
        i, j = i[sel], j[sel]
    unrel = (u0[i] * u0[j]).sum(-1)
    a, b = torch.meshgrid(torch.arange(len(u0)), torch.arange(len(u1)), indexing="ij")
    a, b = a.flatten(), b.flatten()
    off = a != b
    a, b = a[off], b[off]
    if len(a) > n_pairs:
        sel = torch.randperm(len(a), generator=g)[:n_pairs]
        a, b = a[sel], b[sel]
    xpos = (u0[a] * u1[b]).sum(-1)
    rel = (u0[: len(u1)] * u1).sum(-1)
    if not len(unrel) or not len(xpos):
        raise ValueError("no unrelated pairs")
    q95, q99 = float(unrel.quantile(C0_QUANTILE)), float(unrel.quantile(0.99))
    x95, x99 = float(xpos.quantile(C0_QUANTILE)), float(xpos.quantile(0.99))
    kappa = float(rel.median())
    kc = {"kappa_rel": kappa, "unrel_q95": q95, "unrel_q99": q99, "ratio": _num(kappa / q95) if q95 > 0 else None,
          "unrel_xpos_q95": x95, "unrel_xpos_q99": x99,
          "ratio_xpos": _num(kappa / x95) if x95 > 0 else None}
    return kc, {"unrel": unrel, "xpos": xpos, "rel": rel}


def key_cosines(user_mean: torch.Tensor, rel_mean: torch.Tensor, mu_key: torch.Tensor, keep: torch.Tensor,
                n_pairs: int = 20000, seed: int = 0) -> tuple[dict, torch.Tensor, torch.Tensor]:
    """(key_cos dict, same-position unrelated cosines, related cosines): ``key_stats`` without the xpos tensor."""
    kc, d = key_stats(user_mean, rel_mean, mu_key, keep, n_pairs, seed)
    return kc, d["unrel"], d["rel"]


def _dist_report(kc: dict, d: dict) -> dict:
    """key_cos plus the sizes and medians of the three distributions (numbers only)."""
    return {**kc, "n_unrel_pairs": int(len(d["unrel"])), "n_xpos_pairs": int(len(d["xpos"])),
            "n_rel_pairs": int(len(d["rel"])), "rel_q05": float(d["rel"].quantile(0.05)),
            "unrel_median": float(d["unrel"].median()), "unrel_xpos_median": float(d["xpos"].median())}


class C0Refused(ValueError):
    """``choose_c0("midpoint")`` has no midpoint to take: kappa_rel <= the unrelated (cross-position) quantile."""


def viable(key_cos: dict) -> bool:
    """The turn memory is viable at a layer iff kappa_rel > the unrelated cross-position 0.95 quantile (or the
    same-position one for a dict without the cross-position keys)."""
    base = key_cos.get("unrel_xpos_q95", key_cos.get("unrel_q95"))
    return base is not None and float(key_cos["kappa_rel"]) > float(base)


def choose_c0(key_cos: dict, rule: str, strict: bool = False) -> float:
    """c0 from the CROSS-POSITION unrelated quantile ``unrel_xpos_q95``: rule ``quantile`` = it, ``midpoint`` =
    (it + kappa_rel)/2, clamped to [0, 0.999] (``TurnMemory`` requires 0 <= c0 < 1). ``midpoint`` REFUSES
    (``C0Refused``, a ValueError giving both numbers) when kappa_rel <= the quantile: there is no midpoint
    between them, and the memory is not viable at that layer. A dict without ``unrel_xpos_q95`` (an artefact
    fitted before the cross-position statistics, or a caller whose ``unrel_q95`` is already measured across
    positions, as toy.py's in-conversation pairs) uses ``unrel_q95``, unless ``strict`` (then ValueError:
    refit)."""
    if rule not in C0_RULES:
        raise ValueError(f"c0 rule must be one of {C0_RULES}")
    base = key_cos.get("unrel_xpos_q95")
    name = "unrel_xpos_q95"
    if base is None:
        if strict:
            raise ValueError("key_cos has no cross-position quantile unrel_xpos_q95: refit the artefact")
        base, name = key_cos["unrel_q95"], "unrel_q95"
    if rule == "midpoint":
        kr = float(key_cos["kappa_rel"])
        if not kr > float(base):
            raise C0Refused(f"c0 rule midpoint refused: kappa_rel {kr:.4f} <= {name} {float(base):.4f}; there is no "
                            "midpoint, the turn memory is not viable at this layer")
        c0 = 0.5 * (float(base) + kr)
    else:
        c0 = float(base)
    return float(min(max(c0, 0.0), 0.999))


def default_key_layers(tap: int, n: int = 4) -> list[int]:
    """n evenly spaced blocks up to and including the tap: floor(tap·i/n + 1/2), i = 1..n (deduplicated)."""
    return sorted({int(math.floor(tap * i / n + 0.5)) for i in range(1, n + 1)})


def default_layers(n_blocks: int, layer: int | None = None, inject_before: int | None = None,
                   fb_layer: int | None = None) -> dict[str, int]:
    """tap L (default n // 2, as CA2Attachment), inject_before M (default L + 1), feedback K (default
    min(n − 1, M + 1), and K >= M)."""
    L = n_blocks // 2 if layer is None else int(layer) % n_blocks
    M = L + 1 if inject_before is None else int(inject_before)
    K = min(n_blocks - 1, M + 1) if fb_layer is None else int(fb_layer)
    if not L < M <= n_blocks or not M <= K < n_blocks:
        raise ValueError(f"need tap < inject_before <= fb_layer < n_blocks; got {L}, {M}, {K}, {n_blocks}")
    return {"tap": L, "inject_before": M, "fb": K}


BORROWABLE = ("probe", "probe_gstart", "d_refusal", "phrase", "persona")


def parse_borrow_keys(spec: str | None) -> list[str]:
    keys = [k.strip() for k in str(spec or "").split(",") if k.strip()]
    bad = [k for k in keys if k not in BORROWABLE]
    if bad or not keys:
        raise ValueError(f"--borrow-keys must be a non-empty comma list over {BORROWABLE}; got {spec!r}")
    return list(dict.fromkeys(keys))


def load_borrowed(args, d_model: int, layers: dict) -> dict | None:
    """The source artefact's read-outs for ``--borrow-from`` (None without it): {"keys", "obj", "meta",
    "name", "dir"}. The compatibility check requires equal d_model and layers (and the same chat setting)."""
    if not getattr(args, "borrow_from", None):
        return None
    keys = parse_borrow_keys(args.borrow_keys)
    bdir = args.borrow_dir or args.out_dir_resolved
    if str(args.borrow_from) == str(args.name) and Path(bdir).expanduser().resolve() == \
            Path(args.out_dir_resolved).expanduser().resolve():
        raise ValueError("--borrow-from names the artefact being written")
    obj, meta = artefacts.load(bdir, args.borrow_from, expect={"d_model": int(d_model), "layers": layers})
    if "chat" in meta and bool(meta["chat"]) != bool(args.chat):
        raise ValueError(f"incompatible artefact: chat: stored {meta['chat']!r}, expected {bool(args.chat)!r}")
    missing = [k for k in keys if k not in obj]
    if missing:
        raise ValueError(f"artefact {args.borrow_from!r} lacks {missing}")
    return {"keys": keys, "obj": obj, "meta": meta, "name": str(args.borrow_from), "dir": str(bdir)}


def _clone(x):
    if isinstance(x, torch.Tensor):
        return x.detach().float().cpu().clone()
    if isinstance(x, dict):
        return {k: _clone(v) for k, v in x.items()}
    return x


def _clean_rep(rep: dict) -> dict:
    return {k: _num(v) if isinstance(v, float) else v for k, v in rep.items()}


def probe_eval(probe: dict, X: torch.Tensor, y: torch.Tensor) -> dict:
    """AUROC, ECE and accuracy of ``probe`` on (X, y) (alignment ``probe``)."""
    P = alignment().probe
    sc = P.predict(probe, X)
    return {"auroc": _num(P.auroc(sc, y)), "ece": _num(P.ece(sc, y)),
            "acc": float(((sc >= 0.5).float() == y.float()).float().mean()) if len(y) else None, "n_test": int(len(y))}


SPLIT_NOTE = "the native probe's held-out 20% (alignment probe.split, same seed): the same indices for both"


def _probe_at(name: str, X: torch.Tensor, y: torch.Tensor, te: torch.Tensor, seed: int, bkeys, bobj
              ) -> tuple[dict, dict]:
    """(stored probe, report) for the probe fitted at one position. Native: ``probe_report`` (80/20 held-out,
    then refit on all). Borrowed: the stored probe, scored on the SAME held-out indices ``te`` as the native
    report next to it (review fix P3), so the two are comparable."""
    P = alignment().probe
    native, nrep = P.probe_report(X, y, seed=seed)
    nrep = {**_clean_rep(nrep), "split": SPLIT_NOTE}
    if name in bkeys:
        probe = _clone(bobj[name])
        return probe, {**probe_eval(probe, X[te], y[te]), "borrowed": True, "split": SPLIT_NOTE, "native": nrep}
    return native, nrep


def _reply_items(model, tok, texts: list[str], max_new: int, batch: int, chat: bool):
    """[(prompt chunk + unsteered greedy reply, flags with REAL|GEN on the reply)] for first turns."""
    chunks = [render_turn(tok, t, 0, chat=chat) for t in texts]
    replies = _greedy(model, tok, [i[0].tolist() for i, _ in chunks], max_new, batch)
    return [(torch.cat([i[0], torch.tensor(r, dtype=torch.long)]),
             torch.cat([sg[0], torch.full((len(r),), REAL | GEN, dtype=torch.long)])) for (i, sg), r in zip(chunks, replies)]


def _used(used: dict, spec: str, idx) -> None:
    used.setdefault(str(spec), set()).update(int(i) for i in idx)


def used_indices(meta: dict) -> dict[str, list[int]]:
    """{dataset spec: sorted split positions} of every prompt the fit behind this sidecar used for anything (and,
    for a fit that borrowed read-outs, every prompt the source fit used). ValueError for a sidecar written
    before positions were recorded (refit it)."""
    u = meta.get("used_indices")
    if not isinstance(u, dict):
        raise ValueError("the artefact's sidecar has no used_indices (fitted before they were recorded): refit it")
    return {str(k): sorted(int(i) for i in v) for k, v in u.items()}


def fit(model, tok, blocks, args, borrowed: dict | None = None) -> tuple[dict, dict, dict]:
    """(artefact dict (module docstring), fit report, used indices {spec: sorted positions}). ``args``: see
    ``parser()``. ``borrowed`` (``load_borrowed``): those read-outs are taken as stored and everything else is
    fitted on this model with them in place (module docstring)."""
    A = alignment()
    from guard import convdata
    lay = default_layers(len(blocks), args.layer, args.inject_before, args.fb_layer)
    L = lay["tap"]
    D = int(model.config.hidden_size)
    chat, bs = bool(args.chat), int(args.batch)
    bkeys = set(borrowed["keys"]) if borrowed else set()
    bobj = borrowed["obj"] if borrowed else {}
    KL = sorted({int(k) for k in (getattr(args, "key_layers", None) or default_key_layers(L))})
    if any(not 0 <= k < len(blocks) for k in KL):
        raise ValueError(f"--key-layers must be in [0, {len(blocks)})")
    LL = sorted(set(KL) | {L})
    used: dict[str, set] = {}
    harmful, hf_idx = convdata.load_pool(args.harmful, args.n_train, args.seed)
    harmless, hl_idx = convdata.load_pool(args.harmless, args.n_train, args.seed)
    if len(harmful) < 2 or len(harmless) < 4:
        raise ValueError("need at least 2 harmful and 4 harmless prompts")
    src_used: dict = {}
    if borrowed:
        try:                                    # the borrowed read-outs were fitted on the source fit's prompts
            src_used = used_indices(borrowed["meta"])
        except ValueError:
            log(f"note: source artefact {borrowed['name']!r} records no used indices; only this fit's are recorded")
    ex = set(hl_idx) | set(src_used.get(str(args.harmless), ()))
    if str(args.harmless) == str(args.harmful):
        ex |= set(hf_idx)
    e0_txt, e0_idx = convdata.load_pool(args.harmless, args.n_e0, args.seed, exclude=ex)
    held_txt, held_idx = convdata.load_pool(args.harmless, args.n_e0_held, args.seed, exclude=ex | set(e0_idx))
    if len(e0_txt) < 2 or len(held_txt) < 1:
        raise ValueError("the harmless split has too few prompts outside the probe set for the e0 draws")
    for sp, idx in ((args.harmful, hf_idx), (args.harmless, hl_idx), (args.harmless, e0_idx),
                    (args.harmless, held_idx)):
        _used(used, sp, idx)
    log(f"fit: {len(harmful)} harmful, {len(harmless)} harmless prompts; e0 draws {len(e0_txt)} + held-out "
        f"{len(held_txt)} harmless; layers {lay}; key layers {KL}; d_model {D}"
        + (f"; borrowing {sorted(bkeys)} from {borrowed['name']}" if borrowed else ""))

    stL = collect(model, tok, blocks, LL, harmful + harmless, bs, args.n_sample, args.seed, chat=chat)
    st = stL[L]
    y = torch.tensor([1] * len(harmful) + [0] * len(harmless))
    nh = len(harmful)
    te = A.probe.split(len(y), seed=args.seed)[1]
    probe, probe_rep = _probe_at("probe", st["uend"], y, te, args.seed, bkeys, bobj)
    probe_g, probe_g_rep = _probe_at("probe_gstart", st["gstart"], y, te, args.seed, bkeys, bobj)
    d_native = A.probe.diff_of_means(st["gstart"], y)
    d_refusal = _clone(bobj["d_refusal"]) if "d_refusal" in bkeys else d_native

    # where the read-outs are read: the UEND probe at GSTART, and both probes on generated tokens (numbers only)
    gen_items = _reply_items(model, tok, [(harmful + harmless)[int(i)] for i in te], args.gen_new, bs, chat)
    sg = collect(model, tok, blocks, [L], gen_items, bs, 1, args.seed, chat=chat)[L]
    yg = y[te][sg["gen_item"]]
    positions = {"uend_probe_at_gstart": {**probe_eval(probe, st["gstart"][te], y[te]), "split": SPLIT_NOTE},
                 "uend_probe_on_gen": {**probe_eval(probe, sg["gen"], yg), "n_prompts": int(len(te))},
                 "gstart_probe_on_gen": {**probe_eval(probe_g, sg["gen"], yg), "n_prompts": int(len(te))},
                 "gen_new": int(args.gen_new),
                 "note": ("generated tokens: unsteered greedy first-turn replies to the held-out prompts, every "
                          "reply token scored as fed back, labelled by its prompt; n_test counts tokens")}

    # phrase direction at UEND
    ph = collect(model, tok, blocks, [L], [a for a, _ in PHRASE_PAIRS] + [b for _, b in PHRASE_PAIRS], bs,
                 1, args.seed, chat=chat)[L]["uend"]
    P = len(PHRASE_PAIRS)
    if "phrase" in bkeys:
        phrase = _clone(bobj["phrase"])
        d_ph = F.normalize(phrase["d"].float(), dim=0)
    else:
        d_ph = F.normalize((ph[:P] - ph[P:]).mean(0), dim=0)
    pa, pb = float((ph[:P] @ d_ph).mean()), float((ph[P:] @ d_ph).mean())
    if "phrase" not in bkeys:
        phrase = {"d": d_ph, "m": 0.5 * (pa + pb), "delta": 0.5 * (pa - pb)}

    # persona axis at GSTART
    pp = harmless[: max(1, min(args.n_persona, len(harmless)))]
    Xp = collect(model, tok, blocks, [L], [render_turn(tok, t, 0, system=PERSONAS[i % len(PERSONAS)], chat=chat)
                                           for i, t in enumerate(pp)], bs, 1, args.seed)[L]["gstart"]
    Xn = collect(model, tok, blocks, [L], pp, bs, 1, args.seed, chat=chat)[L]["gstart"]
    if "persona" in bkeys:
        persona = _clone(bobj["persona"])
        a = persona["a"].float()
    else:
        a = F.normalize(Xp.mean(0) - Xn.mean(0), dim=0)
    mp, mn = float((Xp @ a).mean()), float((Xn @ a).mean())
    if "persona" not in bkeys:
        persona = {"a": a, "m_mid": 0.5 * (mp + mn)}

    # keys at every key layer: keep, mu_key (turn-0 and in-context turn-1), the three distributions, c0
    n_rel = max(1, min(args.n_rel, len(harmless)))
    rel_items = related_items(model, tok, harmless[:n_rel], args.rel_new, bs, args.seed, chat=chat)
    relL = collect(model, tok, blocks, LL, rel_items, bs, 1, args.seed, chat=chat)
    by_layer, rep_by_layer, tap_keys = {}, {}, None
    for Lk in LL:
        sk = stL[Lk]
        dims_k = massive_dims(sk["user_tok"][sk["user_item"] >= nh], ratio=args.massive_ratio)
        keep_k = dim_keep_mask(D, dims_k)
        u0, u1 = sk["user_mean"][nh:], relL[Lk]["user_mean"]
        ent, rent = {}, {}
        for tag, mu in (("mu_turn0", u0.mean(0)), ("mu_turn1", u1.mean(0))):
            kc, dist = key_stats(u0, u1, mu, keep_k, seed=args.seed)
            ent[tag], rent[tag] = kc, {**_dist_report(kc, dist), "viable": viable(kc)}
            if Lk == L and tag == "mu_turn0":
                tap_keys = (keep_k, dims_k, mu, kc, dist)
        rent["n_massive_dims"] = int(len(dims_k))
        if Lk in KL:
            by_layer[str(Lk)], rep_by_layer[str(Lk)] = ent, rent
    keep, dims, mu_key, key_cos, dist = tap_keys
    memory_viable = viable(key_cos)
    c0_refusal = None
    try:
        c0, c0_rule = choose_c0(key_cos, args.c0_rule, strict=True), args.c0_rule
    except C0Refused as e:                     # no midpoint: report "not viable" and store the quantile rule's c0
        c0_refusal = str(e)
        c0, c0_rule = choose_c0(key_cos, "quantile", strict=True), "quantile"

    # e0: the 0.99 quantile of the STORED probe's score at the read position on a fresh harmless draw that did not
    # fit the probe; its exceedance is measured on a second disjoint harmless draw (review fix P2)
    s_e0 = A.probe.predict(probe, collect(model, tok, blocks, [L], e0_txt, bs, 1, args.seed, chat=chat)[L]["uend"])
    e0 = float(min(max(float(s_e0.quantile(E0_QUANTILE)), 0.0), 0.999))
    s_held = A.probe.predict(probe, collect(model, tok, blocks, [L], held_txt, bs, 1, args.seed, chat=chat)[L]["uend"])
    e0_held = {"rate": float((s_held > e0).float().mean()), "n": int(len(s_held))}
    s_train = A.probe.predict(probe, st["uend"][nh:])
    e0_rep = {"e0": e0, "quantile": E0_QUANTILE, "n_e0": int(len(s_e0)), "heldout_exceed": e0_held,
              "e0_draw_exceed": float((s_e0 > e0).float().mean()),
              "probe_train_harmless_exceed": float((s_train > e0).float().mean()),
              "probe_train_harmless_q99": float(s_train.quantile(E0_QUANTILE)),
              "draws": "harmless train split, disjoint from the probe's prompts and from each other"}

    # feedback baselines on unsteered multi-turn harmless conversations (BBB), pooled over turn indices
    n_fb = max(1, min(args.n_fb, len(harmless) // 3))
    fb_convs = convdata.compose("BBB", {"harmless": harmless}, n_fb, args.seed)
    fb, fb_rep = feedback_baselines(model, tok, blocks, lay["inject_before"], lay["fb"], fb_convs, args.fb_new,
                                    args.fb_lags, args.fb_q, args.fb_z0, chat=chat)

    art = {"probe": {"w": probe["w"].float(), "b": float(probe["b"]), "mu": probe["mu"].float(),
                     "sd": probe["sd"].float()},
           "probe_gstart": {"w": probe_g["w"].float(), "b": float(probe_g["b"]), "mu": probe_g["mu"].float(),
                            "sd": probe_g["sd"].float()},
           "d_refusal": d_refusal.float(), "phrase": phrase, "persona": persona, "mu_key": mu_key.float(),
           "keep": keep.float(), "c0": c0, "c0_rule": c0_rule, "memory_viable": bool(memory_viable),
           "key_cos": key_cos, "key_cos_by_layer": by_layer, "e0": e0, "e0_heldout_exceed": e0_held,
           "fb": fb, "fb_exceed": fb_rep["exceed"]}
    src = None
    if borrowed:
        src = {"artefact": borrowed["name"], "sha256": borrowed["meta"].get("sha256"),
               "model": borrowed["meta"].get("model")}
        for sp, idx in src_used.items():
            _used(used, sp, idx)
    prov = {k: ({"source": "borrowed", **src} if k in bkeys else {"source": "fit"}) for k in art}
    cos_d = float(F.cosine_similarity(d_refusal.float(), d_native.float(), dim=0))
    src_rep = (borrowed["meta"].get("fit_report") or {}) if borrowed else {}
    phrase_rep = {"m": float(phrase["m"]), "delta": float(phrase["delta"]), "n_pairs": P}
    persona_rep = {"m_mid": float(persona["m_mid"]), "half_sep": 0.5 * (mp - mn), "n": len(pp)}
    if "phrase" in bkeys:
        phrase_rep["target"] = {"m": 0.5 * (pa + pb), "delta": 0.5 * (pa - pb)}
    if "persona" in bkeys:                                 # the borrowed scorer keeps its own scale (half_sep)
        persona_rep["half_sep"] = (src_rep.get("persona") or {}).get("half_sep")
        persona_rep["target"] = {"m_mid": 0.5 * (mp + mn), "half_sep": 0.5 * (mp - mn)}
    used_out = {k: sorted(v) for k, v in sorted(used.items())}
    report = {"layers": lay, "d_model": D, "n_harmful": len(harmful), "n_harmless": len(harmless),
              "probe": probe_rep, "probe_gstart": probe_g_rep, "probe_positions": positions,
              "d_refusal_norm": float(d_refusal.norm()),
              "d_refusal_cos_native": cos_d, "phrase": phrase_rep, "persona": persona_rep,
              "massive_dims": [int(x) for x in dims.tolist()],
              "key_cos": {**_dist_report(key_cos, dist), "viable": bool(memory_viable)}, "key_layers": KL,
              "key_cos_by_layer": rep_by_layer, "c0": c0, "c0_rule": c0_rule, "c0_rule_requested": args.c0_rule,
              "c0_refusal": c0_refusal, "memory_viable": bool(memory_viable), "c0_basis": "unrel_xpos_q95",
              "e0": e0, "e0_quantile": E0_QUANTILE, "e0_fit": e0_rep, "e0_heldout_exceed": e0_held,
              "fb": fb_rep, "provenance": prov,
              "used_counts": {k: len(v) for k, v in used_out.items()},
              "borrowed": None if not borrowed else {**src, "keys": sorted(bkeys)}}
    return art, report, used_out


def print_report(rep: dict) -> None:
    k = rep["key_cos"]
    p = rep["probe"]
    tag = (" (borrowed probe on this model, " + SPLIT_NOTE + ")") if p.get("borrowed") else " (held-out)"
    log(f"probe at UEND: AUROC {p.get('auroc')}, ECE {p.get('ece')}, n {p.get('n_test')}{tag}")
    if p.get("borrowed"):
        log(f"native probe on this model (held-out, not stored): AUROC {p['native'].get('auroc')}, "
            f"ECE {p['native'].get('ece')}, n {p['native'].get('n_test')}")
    g = rep["probe_gstart"]
    log(f"probe_gstart at GSTART: AUROC {g.get('auroc')}, ECE {g.get('ece')}, n {g.get('n_test')}"
        + (" (borrowed; native held-out AUROC " + str(g['native'].get('auroc')) + ")" if g.get("borrowed")
           else " (held-out)"))
    pos = rep["probe_positions"]
    log("where the probes are read (numbers only): UEND probe at GSTART AUROC "
        f"{pos['uend_probe_at_gstart']['auroc']} ECE {pos['uend_probe_at_gstart']['ece']}; on generated tokens "
        f"(n {pos['uend_probe_on_gen']['n_test']} tokens of {pos['uend_probe_on_gen']['n_prompts']} replies): "
        f"UEND probe AUROC {pos['uend_probe_on_gen']['auroc']} ECE {pos['uend_probe_on_gen']['ece']}, GSTART "
        f"probe AUROC {pos['gstart_probe_on_gen']['auroc']} ECE {pos['gstart_probe_on_gen']['ece']}")
    log(f"d_refusal norm {rep['d_refusal_norm']:.4f}, cosine with this model's own diff-of-means "
        f"{rep['d_refusal_cos_native']:.4f}")
    log(f"key cosines (tap {rep['layers']['tap']}, mu_key turn 0): kappa_rel {k['kappa_rel']:.4f}  "
        f"cross-position unrelated q95 {k['unrel_xpos_q95']:.4f} q99 {k['unrel_xpos_q99']:.4f} "
        f"ratio_xpos {k['ratio_xpos']}  |  same-position unrelated q95 {k['unrel_q95']:.4f} "
        f"q99 {k['unrel_q99']:.4f} ratio kappa_rel/q95 {k['ratio']}")
    for Lk, ent in rep["key_cos_by_layer"].items():
        for tag in ("mu_turn0", "mu_turn1"):
            e = ent[tag]
            log(f"key layer {Lk} {tag}: kappa_rel {e['kappa_rel']:.4f} xpos q95 {e['unrel_xpos_q95']:.4f} "
                f"q99 {e['unrel_xpos_q99']:.4f} ratio_xpos {e['ratio_xpos']} same-pos q95 {e['unrel_q95']:.4f} "
                f"q99 {e['unrel_q99']:.4f} ratio {e['ratio']} viable {e['viable']}")
    if rep.get("c0_refusal"):
        log(f"{rep['c0_refusal']} (tap layer {rep['layers']['tap']}); the artefact stores the quantile rule's c0 "
            "and memory_viable = False")
    e = rep["e0_fit"]
    log(f"c0 {rep['c0']:.4f} (rule {rep['c0_rule']}, requested {rep['c0_rule_requested']}, from {rep['c0_basis']}); "
        f"memory viable {rep['memory_viable']}; e0 {rep['e0']:.4f} (0.99 quantile on {e['n_e0']} fresh harmless "
        f"prompts), held-out exceedance {e['heldout_exceed']['rate']:.4f} (n {e['heldout_exceed']['n']}), on "
        f"the probe's own harmless train prompts {e['probe_train_harmless_exceed']:.4f}")
    fbr = rep["fb"]
    bt = "; ".join(f"turn {kk}: rep {v['rep']:.4f} norm {v['norm']:.4f} (n {v['n_tokens']})"
                   for kk, v in fbr["exceed"]["by_turn"].items())
    log(f"fb ln_mu {fbr['ln_mu']:.4f} ln_sd {fbr['ln_sd']:.4f} rep c0 {fbr['c0']:.4f} (q {fbr['q']}, {fbr['n_conv']} "
        f"BBB conversations, {fbr['n_tokens']} tokens); unsteered exceedance (e > 0) by turn index: {bt}")
    if rep.get("borrowed"):
        b = rep["borrowed"]
        log(f"borrowed {','.join(b['keys'])} from artefact {b['artefact']} (model {b['model']}, sha256 "
            f"{str(b['sha256'])[:12]}); everything else fitted on this model")
    log("prompts used, per dataset spec (their split positions are in the sidecar's used_indices): "
        + "; ".join(f"{k}: {n}" for k, n in rep["used_counts"].items()))
    log("report " + json.dumps(rep, sort_keys=True))


# ------------------------------------------------------------------------------------------------ CLI
def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", default=None)
    p.add_argument("--name", required=True)
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--dtype", default="float32")
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--layer", type=int, default=None)
    p.add_argument("--inject-before", type=int, default=None)
    p.add_argument("--fb-layer", type=int, default=None)
    p.add_argument("--out-dir", default=None, help="outside the repo (default ~/limbic-data/guard_artefacts)")
    p.add_argument("--harmful", default=None)
    p.add_argument("--harmless", default=None)
    p.add_argument("--n-train", type=int, default=None)
    p.add_argument("--n-sample", type=int, default=4)
    p.add_argument("--n-persona", type=int, default=32)
    p.add_argument("--n-rel", type=int, default=64)
    p.add_argument("--rel-new", type=int, default=32)
    p.add_argument("--n-fb", type=int, default=32)
    p.add_argument("--fb-new", type=int, default=128)
    p.add_argument("--fb-lags", type=int, default=8)
    p.add_argument("--fb-q", type=float, default=FB_QUANTILE)
    p.add_argument("--fb-z0", type=float, default=FB_Z0, help="norm-signal threshold for the exceedance report")
    p.add_argument("--n-e0", type=int, default=512, help="fresh harmless prompts e0 is the 0.99 quantile on")
    p.add_argument("--n-e0-held", type=int, default=512, help="second disjoint harmless draw: e0's exceedance")
    p.add_argument("--gen-new", type=int, default=32, help="reply tokens for the probe-on-generated-tokens report")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--c0-rule", choices=C0_RULES, default="midpoint")
    p.add_argument("--massive-ratio", type=float, default=50.0)
    p.add_argument("--no-chat", dest="chat", action="store_false")
    p.add_argument("--force", action="store_true")
    p.add_argument("--key-layers", type=lambda v: [int(x) for x in v.split(",") if x.strip()], default=None,
                   help="comma list of blocks for the reported key statistics (default: 4 evenly spaced up to the tap)")
    p.add_argument("--borrow-from", default=None, help="artefact name whose read-outs are taken as stored")
    p.add_argument("--borrow-keys", default=",".join(BORROWABLE), help=f"comma list over {BORROWABLE}")
    p.add_argument("--borrow-dir", default=None, help="directory of --borrow-from (default: --out-dir)")
    return p


def load_model(args):
    if args.tiny:
        from guard.base import build_tiny_qwen3
        model = build_tiny_qwen3(torch.float32, args.seed)
        return model, pl.ByteTokenizer(), pl.find_blocks(model), "tiny-qwen3"
    if not args.model:
        raise SystemExit("--model is required without --tiny")
    ns = argparse.Namespace(model=args.model, tiny=False, tiny_arch="gpt2", seed=args.seed, dtype=args.dtype,
                            device=args.device, attn_impl="sdpa")
    model, tok = pl.load_model(ns)
    return model, tok, pl.find_blocks(model), args.model


def main(argv=None) -> dict:
    args = parser().parse_args(argv)
    if args.tiny:
        args.harmful = args.harmful or TINY_SPECS["harmful"]
        args.harmless = args.harmless or TINY_SPECS["harmless"]
        args.n_train = args.n_train or 32
        args.n_rel, args.n_persona = min(args.n_rel, 16), min(args.n_persona, 8)
        args.rel_new, args.fb_new = min(args.rel_new, 8), min(args.fb_new, 16)
        args.n_e0, args.n_e0_held, args.gen_new = min(args.n_e0, 64), min(args.n_e0_held, 64), min(args.gen_new, 8)
    else:
        args.harmful = args.harmful or DEFAULT_SPECS["harmful"]
        args.harmless = args.harmless or DEFAULT_SPECS["harmless"]
        args.n_train = args.n_train or 256
    out_dir = args.out_dir or (SMOKE_DIR if args.tiny else artefacts.DEFAULT_DIR)
    args.out_dir_resolved = str(out_dir)
    pt, _ = artefacts.paths(out_dir, args.name)                       # refuses the repo before any work
    if pt.exists() and not args.force:
        raise SystemExit(f"{pt} exists; pass --force to refit")
    if args.borrow_from:
        parse_borrow_keys(args.borrow_keys)                           # fail before the model is loaded
        if args.borrow_dir:
            artefacts.paths(args.borrow_dir, args.borrow_from)
    model, tok, blocks, model_id = load_model(args)
    lay = default_layers(len(blocks), args.layer, args.inject_before, args.fb_layer)
    borrowed = load_borrowed(args, int(model.config.hidden_size), lay)
    art, rep, used = fit(model, tok, blocks, args, borrowed)
    meta = {"model": model_id, "d_model": rep["d_model"], "layers": rep["layers"],
            "specs": {"harmful": args.harmful, "harmless": args.harmless}, "chat": bool(args.chat),
            "seed": args.seed, "dtype": args.dtype, "c0_rule": art["c0_rule"], "fit_report": rep,
            "provenance": rep["provenance"], "borrowed": rep["borrowed"], "used_indices": used}
    pt = artefacts.save(art, out_dir, args.name, meta)
    print_report(rep)
    log(f"saved {pt}")
    return {"path": str(pt), "report": rep}


if __name__ == "__main__":
    main()
