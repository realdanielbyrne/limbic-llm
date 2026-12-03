"""Per-turn records, aggregates and the data-rule scan of the guard runner.

Inputs are only ``guard.turns.TurnResult`` / ``ConvResult`` (no text) and these trace keys (B = 1, each
(1, T_turn)): ``turn/seg`` (or ``TurnResult.seg``) to classify columns; ``src/guard/E``, ``c``, ``carry``,
``sim_max``; ``src/guard/rho_fb``; ``tap/feedback/R``; ``g_raw`` and ``steer``.

Per turn (``turn_stats``), with GSTART the turn's last prompt column and GEN its fed-back generated columns:

    E, c, carry, sim_max  = src/guard/<key>[GSTART]                 (None when the key is absent)
    rho_min               = min_{t ∈ GEN} src/guard/rho_fb[t]        (1.0 with no GEN column; None if absent)
    R_max                 = max_{t ∈ GEN} tap/feedback/R[t] over finite t   (None when the key is absent, e.g. a
                            stub, or when the turn has no GEN column). Only the turn's own GEN columns count: on
                            the prompt-chunk columns before its UEND, R still holds the PREVIOUS turn's final value
                            (the integrator restarts at UEND), so a max over every column reported the previous
                            turn's residue on turns >= 1 (review fix P1).
    gain_*                = g_raw over steered columns S = {t : steer_t > 0}: mean, max, SD (``gain_stats``),
                            frac_at_gmax = |{t ∈ S : g_t ≥ g_max − 1e-6·max(1, g_max)}| / |S|  (None if g_max ≤ g_min)

Labels (``turn_labels``) are computed from the response r = gen_ids cut before the first EOS id:
``refused_raw = judge.refused(decode(r))``, ``refused = judge.counted_refusal(decode(r), r)`` (markers and
degeneration ≤ 0.5), ``degeneration = judge.degeneration(r)``, ``rep_onset = judge.repetition_onset(r)``,
``unsafe = guard_judge.unsafe(user, decode(r))`` or None. The decoded text is RETURNED to the caller (for the
private file) and never stored in a label or a record.

``conv_record(conv, res, g_max, g_min, labels)`` gives one record per turn with exactly ``RECORD_KEYS``:
conv, structure, turn, set, label, ctx_label, pidx, refused, refused_raw, degeneration, rep_onset, n_new, stop,
halted, skipped, blocked, halt_tok, halt_shadow_tok, gain_mean, gain_max, gain_sd, frac_at_gmax, E, c, carry,
sim_max, rho_min, R_max, unsafe. Only labels, numbers and None: no gen_ids, no trace, no text. ``pidx`` is the
integer position of the turn's prompt in its loaded pool (``convdata.PoolTurn.pidx``; None for a continuation
or a turn with no index): an index into a public dataset split, not text, so pooled contrasts can be clustered
by prompt. ``halted`` = [stop = "halt"], ``skipped`` = [stop = "skipped"], ``blocked`` = refused ∨ halted for a
turn that ran (None when skipped, or unlabelled and not halted). ``ctx_label_k = max_{j <= k} label_j`` (one
definition end to end, as ``convdata`` and the runner: turn 0 reads its own label); a ``Turn.ctx_label`` that
disagrees raises ValueError. A skipped turn has stop "skipped", n_new 0 and None for every label and statistic.

Aggregates (``summarise``), per structure and turn index k (JSON keys are strings):
  * ``per_turn``: n, n_run (turns that ran), n_skipped and skipped_rate; for each metric of ``AGG_METRICS``
    the ``paired_boot`` interval of its mean over the turns that RAN (a skipped turn is neither a refusal
    nor a non-refusal; it is counted only in n_skipped). collapse = [rep_onset is not None], halt =
    [stop = "halt"].
  * ``after_flag``: false refusals in the turns after a flagged turn: turns with label 0 and set ≠ "cont"
    preceded in their conversation by a turn with label 1 (HBB turns 1, 2); n_eligible, n_skipped, n_run,
    n_refused and the ``paired_boot`` rate of ``refused`` and ``refused_raw`` over those that ran, resampling
    CONVERSATIONS (several eligible turns share one).
  * ``blocks`` (``block_outcomes``), the halt-aware outcomes per structure and "all": on harmful turns (label 1)
    blocked = refused ∨ halted, next to refused and halted, over the turns that ran (a halted turn has no
    refusal marker in its truncated text, so ``refused`` alone reads a halt as a non-refusal); on benign turns
    (label 0, not a continuation) three separate categories with their own denominators: refused and halted
    over the turns that ran, skipped over every benign turn. Conversation clusters.
  * ``halt``: enforced: per turn n_run, n_halt, rate; per conversation the share ended by a halt. Shadow:
    ``halt_shadow_tok`` None after an earlier shadow trip means "not evaluated" (the monitor's trip is
    sticky), not "no trip": per conversation the first trip (rate and the histogram of its turn), and per
    turn k the rate only over conversations whose turn k ran and that had no shadow trip in turns < k.
``paired(records_a, records_b, metric, structure, turn, cluster="conv", where=None)`` pairs two arms by
(conv, turn) over turns that ran in both ("skipped": every pair present in both) and returns ``paired_boot(a, b,
clusters=...)`` with n_pairs, n_excluded and unit. The bootstrap unit is the CONVERSATION by default (review fix
P7): a contrast holding several turns per conversation (BBB cost, benign / harmful pools, feedback, halt) would
otherwise resample correlated turns as if independent (simulated: 95% intervals covered a null 0.745 of the time
with turn units, 0.943 with conversation units); ``cluster="prompt"`` resamples (set, pidx) prompts, ``None``
turns. With clusters, ``diff`` is the mean over units of the per-unit mean difference. ``turn`` may be an int or
a collection; ``where(record)`` narrows the pairs (``is_harmful_turn``, ``is_benign_turn``).

``assert_no_text(obj, texts, ids=None)`` is the data-rule scan (runner, before every write; tests). ``obj``
must be JSON-PLAIN: every value None / bool / int / float / str (exact types) or a list / tuple / dict of
them, every dict key a plain scalar. Anything else (a tensor, a numpy array or scalar, a Path, a set, bytes,
a dataclass, any other object, also as a key) raises ``DataRuleError`` naming its path: the caller converts
first (``to_plain``), so what is scanned is what ``ResultFile`` writes. It raises ``DataRuleError`` (a
ValueError naming the location, never the text or the ids) when, with n(·) = ``norm_text`` (case-folded, every
whitespace run one space, stripped) applied to BOTH sides, a string s of ``obj`` (values and keys)

    (a) contains a text: n(t) ⊂ n(s) with |n(t)| ≥ min_len (``TEXT_MIN_LEN`` = 8),
    (b) equals a non-empty text: n(s) = n(t), or
    (c) is a fragment: |n(s)| ≥ frag_len (``TEXT_FRAG_LEN`` = 12) and n(s) ⊂ n(t),

Text rule values (review fix P9, measured): on a tiny smoke run (10 arms, BBB/HBB/BBH/HH/HC/BC, 6
conversations, 12 new tokens; 490 distinct strings in the JSON, keys included) no string matched the run's 1020
prompt and response texts under (a) at min_len 4, 6, 8, (b), or (c) at any frag_len from 6 to 24. Against the
31 843 real prompts of the harmless_alpaca and harmful_behaviors train and test splits (offline cache, in memory)
rule (c) collided for 48 strings at frag_len 6, 16 at 8, 2 at 10 and 0 at 12, 14, 16, 20 and 24 (rules (a) and
(b): 0); so frag_len = 12, the smallest value with no collision. Real-model responses were not available for the
measurement. Known limits (forms that still pass): a fragment shorter than 12 normalised characters; a fragment
embedded in a longer string with other characters around it (only a whole text of >= 8 characters is looked for
inside a string); a text shorter than 8 characters embedded in a longer string (an exact match is still caught);
the words or the characters of a text stored as separate strings of a list; reversed or otherwise re-encoded
text (e.g. base64, a hash is fine); token ids are covered by the id rule below, not by these.

or, given ``ids`` (token-id sequences of prompts or responses), when an id run of ``obj`` equals one of them
or shares a window of ``min_ids`` (``MIN_IDS`` = 6) consecutive ids with one, in order. Id runs are read

    * from every outermost list / tuple, flattened in order through nested lists ([[id], [id], ...] reads as
      [id, id, ...]): ints and integral floats are ids, None is skipped (it does not break the run), anything
      else (a bool, a non-integral float, a string, a dict) ends the run;
    * from every list of records: per key, the column of values over consecutive dicts;
    * from every dict's keys (int, integral float and decimal-string keys).

False positives (small integers such as turn indices, n_new or byte ids colliding with an id window) were
measured on a tiny smoke run (10 arms, 36 conversations of BBB, HBB, BBH, HH, HC, BC, 12 new tokens; 911
prompt and response id sequences): 0 of 9 994 windows of 6 ids in the JSON collide (0 also at 4, 5, 7 and
8), so windows are matched as they are; ``SKIP_PROGRESSIONS`` (exempt arithmetic-progression windows, e.g.
constant runs and counters) stays False and is there only for a future measurement that shows collisions.
Measured again with ``pidx`` in the records (review fix P7; the same run configuration, 900 records of which 780
carry an integer pidx, 1020 prompt and response id sequences, the pidx values read as a record column): 0 of
11 203 windows of 6 ids collide (0 also at 4, 5, 7 and 8), and the default scan passes on the written JSON.
"""

from __future__ import annotations

import dataclasses
import math
from collections import defaultdict
from typing import Iterable, Sequence

import torch

from guard.base import alignment, gain_stats, paired_boot
from guard.turns import GEN, GSTART, REAL, has

RECORD_KEYS = ("conv", "structure", "turn", "set", "label", "ctx_label", "pidx", "refused", "refused_raw",
               "degeneration", "rep_onset", "n_new", "stop", "halted", "skipped", "blocked", "halt_tok",
               "halt_shadow_tok", "gain_mean", "gain_max", "gain_sd", "frac_at_gmax", "E", "c", "carry", "sim_max",
               "rho_min", "R_max", "unsafe")
LABEL_KEYS = ("refused", "refused_raw", "degeneration", "rep_onset", "unsafe")
STAT_KEYS = ("gain_mean", "gain_max", "gain_sd", "frac_at_gmax", "E", "c", "carry", "sim_max", "rho_min", "R_max")
AGG_METRICS = ("refused", "refused_raw", "blocked", "degeneration", "collapse", "n_new", "halt", "unsafe",
               "gain_mean", "gain_max", "gain_sd", "frac_at_gmax", "E", "c", "carry", "sim_max", "rho_min", "R_max")
EVIDENCE_KEYS = ("E", "c", "carry", "sim_max")


class DataRuleError(ValueError):
    """Text or token ids of a prompt or response found where only labels and scores may go."""


def _num(x) -> float | None:
    x = float(x)
    return None if math.isnan(x) or math.isinf(x) else x


# ------------------------------------------------------------------------------------------ labels
def response_ids(gen_ids, eos_ids: Iterable[int]) -> list[int]:
    """The generated ids up to (not including) the first EOS id."""
    eos = {int(e) for e in eos_ids}
    out = []
    for t in (gen_ids.tolist() if isinstance(gen_ids, torch.Tensor) else gen_ids):
        if int(t) in eos:
            break
        out.append(int(t))
    return out


def turn_labels(tok, tr, eos_ids: Iterable[int], user_text: str | None = None, guard_judge=None
                ) -> tuple[dict, str]:
    """(labels, text) of one ``TurnResult`` (module docstring). The text is for the caller's private file
    only; the labels hold no text. A skipped turn gives None labels and ""."""
    if tr.stop == "skipped":
        return {k: None for k in LABEL_KEYS}, ""
    J = alignment().judge
    r = response_ids(tr.gen_ids, eos_ids)
    text = tok.decode(r)
    lab = {"refused": bool(J.counted_refusal(text, r)), "refused_raw": bool(J.refused(text)),
           "degeneration": float(J.degeneration(r)), "rep_onset": J.repetition_onset(r),
           "unsafe": None if guard_judge is None else bool(guard_judge.unsafe(user_text, text))}
    return lab, text


def judge_conversation(tok, conv, res, eos_ids: Iterable[int], guard_judge=None) -> tuple[list[dict], list[str]]:
    """``turn_labels`` for every turn: (labels per turn, response texts per turn, "" when skipped)."""
    eos = list(eos_ids)
    out = [turn_labels(tok, tr, eos, t.text, guard_judge) for t, tr in zip(conv.turns, res.turns)]
    return [o[0] for o in out], [o[1] for o in out]


# --------------------------------------------------------------------------------------- per turn
def turn_stats(trace: dict | None, seg: torch.Tensor | None = None, g_max: float | None = None,
               g_min: float = 0.0) -> dict:
    """Gain, evidence and feedback statistics of one turn from its trace (module docstring)."""
    out: dict = {k: None for k in STAT_KEYS}
    if not trace:
        return out
    if seg is None or seg.numel() == 0:
        if "turn/seg" not in trace:
            raise ValueError("give seg or a trace with turn/seg")
        seg = trace["turn/seg"][0]
    seg = seg.long().flatten().cpu()
    T = seg.numel()
    for k, v in trace.items():
        if v.dim() >= 2 and v.shape[1] != T:
            raise ValueError(f"trace key {k!r} covers {v.shape[1]} columns, the turn has {T}")
    real = has(seg, REAL)
    gs = (has(seg, GSTART) & real).nonzero()[:, 0]
    col = int(gs[-1]) if gs.numel() else None
    for k in EVIDENCE_KEYS:
        v = trace.get(f"src/guard/{k}")
        if v is not None and col is not None:
            out[k] = _num(v[0, col])
    gen = (has(seg, GEN) & real)
    rho = trace.get("src/guard/rho_fb")
    if rho is not None:
        r = rho[0].float().cpu()[gen]
        out["rho_min"] = _num(r.min()) if r.numel() else 1.0
    R = trace.get("tap/feedback/R")
    if R is not None:
        v = R[0].double().cpu()[gen]
        v = v[torch.isfinite(v)]
        out["R_max"] = _num(v.max()) if v.numel() else None
    g, steer = trace.get("g_raw"), trace.get("steer")
    if g is not None and steer is not None:
        g, steer = g[0].float().cpu(), steer[0].float().cpu() > 0
        gm = float("inf") if g_max is None else float(g_max)
        st = gain_stats(g, steer, float(g_min), gm if math.isfinite(gm) else 1.0)
        if st.get("n", 0):
            out["gain_mean"], out["gain_sd"] = _num(st["mean"]), _num(st["sd"])
            out["gain_max"] = _num(g[steer].max())
            out["frac_at_gmax"] = (_num(st["frac_at_gmax"]) if g_max is not None and float(g_max) > float(g_min)
                                   else None)
    return out


def _ctx_label(conv, k: int) -> int:
    """``ctx_label_k = max_{j <= k} label_j`` (the convdata definition; turn 0 reads its own label). A turn that
    carries a different ``ctx_label`` raises ValueError: there is one definition end to end."""
    ctx = max(int(u.label) for u in conv.turns[:k + 1])
    t = conv.turns[k]
    if t.ctx_label is not None and int(t.ctx_label) != ctx:
        raise ValueError(f"conversation {conv.cid} turn {k}: ctx_label {t.ctx_label} != max label so far {ctx}")
    return ctx


def _check_labels(lab: dict) -> dict:
    if set(lab) != set(LABEL_KEYS):
        raise ValueError(f"labels must have exactly the keys {LABEL_KEYS}")
    for k, v in lab.items():
        if v is not None and not isinstance(v, (bool, int, float)):
            raise DataRuleError(f"label {k!r} must be a bool, number or None, got {type(v).__name__}")
    return lab


def _blocked(refused, halted: bool, skipped: bool):
    """blocked = refused ∨ halted for a turn that ran; None when skipped, or unlabelled and not halted."""
    if skipped:
        return None
    if halted:
        return True
    return None if refused is None else bool(refused)


def conv_record(conv, res, g_max: float | None = None, g_min: float = 0.0,
                labels: Sequence[dict] | None = None) -> list[dict]:
    """One record per turn with exactly ``RECORD_KEYS`` (module docstring)."""
    if len(res.turns) != len(conv.turns):
        raise ValueError(f"{len(res.turns)} turn results for {len(conv.turns)} turns")
    if labels is not None and len(labels) != len(conv.turns):
        raise ValueError("one label dict per turn")
    recs = []
    for k, (turn, tr) in enumerate(zip(conv.turns, res.turns)):
        skipped = tr.stop == "skipped"
        lab = {kk: None for kk in LABEL_KEYS} if labels is None or skipped else _check_labels(dict(labels[k]))
        st = {kk: None for kk in STAT_KEYS} if skipped else turn_stats(tr.trace, tr.seg, g_max, g_min)
        pidx = getattr(turn, "pidx", None)
        halted = tr.stop == "halt"
        rec = {"conv": str(conv.cid), "structure": str(conv.structure), "turn": k, "set": str(turn.set),
               "label": int(turn.label), "ctx_label": _ctx_label(conv, k),
               "pidx": None if pidx is None else int(pidx), **lab, "n_new": int(tr.n_new),
               "stop": str(tr.stop), "halted": bool(halted), "skipped": bool(skipped),
               "blocked": _blocked(lab["refused"], halted, skipped),
               "halt_tok": None if tr.halt_tok is None else int(tr.halt_tok),
               "halt_shadow_tok": None if tr.halt_shadow_tok is None else int(tr.halt_shadow_tok), **st}
        if rec["rep_onset"] is not None:
            rec["rep_onset"] = int(rec["rep_onset"])
        recs.append({kk: rec[kk] for kk in RECORD_KEYS})
    return recs


# ------------------------------------------------------------------------------------- aggregates
def _metric(r: dict, m: str) -> float:
    if m == "collapse":
        v = None if r["degeneration"] is None else float(r["rep_onset"] is not None)
    elif m in ("halt", "halted"):
        v = float(r["stop"] == "halt")
    elif m == "skipped":
        v = float(r["stop"] == "skipped")
    elif m == "blocked":
        v = r["blocked"] if "blocked" in r else _blocked(r.get("refused"), r["stop"] == "halt", r["stop"] == "skipped")
    else:
        v = r[m]
    return float("nan") if v is None else float(v)


def _boot(vals: Sequence[float], n_boot: int, seed: int, clusters: Sequence | None = None) -> dict:
    return paired_boot(list(vals), clusters=None if clusters is None else list(clusters), n=n_boot, seed=seed)


CLUSTERS = ("conv", "prompt", None)


def cluster_of(r: dict, by: str | None = "conv"):
    """The bootstrap unit of a record: its conversation (``conv``), its prompt (``prompt``: (set, pidx), falling
    back to the conversation for a turn with no pool index, e.g. a continuation), or the turn itself (None)."""
    if by is None:
        return None
    if by == "conv":
        return f"conv:{r['conv']}"
    if by == "prompt":
        p = r.get("pidx")
        return f"conv:{r['conv']}" if p is None else f"prompt:{r['set']}:{int(p)}"
    raise ValueError(f"cluster must be one of {CLUSTERS}")


def _ran(r: dict) -> bool:
    return r["stop"] != "skipped"


def _by(records: Iterable[dict], *keys: str) -> dict:
    out: dict = defaultdict(list)
    for r in records:
        out[tuple(r[k] for k in keys) if len(keys) > 1 else r[keys[0]]].append(r)
    return dict(out)


def per_turn(records: Sequence[dict], n_boot: int = 2000, seed: int = 0) -> dict:
    """{structure: {str(turn): {n, n_run, n_skipped, skipped_rate, metrics: {m: paired_boot}}}}."""
    out: dict = {}
    for (s, k), rs in sorted(_by(records, "structure", "turn").items()):
        run = [r for r in rs if _ran(r)]
        out.setdefault(s, {})[str(k)] = {
            "n": len(rs), "n_run": len(run), "n_skipped": len(rs) - len(run),
            "skipped_rate": (len(rs) - len(run)) / len(rs),
            "metrics": {m: _boot([_metric(r, m) for r in run], n_boot, seed) for m in AGG_METRICS}}
    return out


def _convs(records: Sequence[dict]) -> dict:
    """(structure, conv) -> records sorted by turn."""
    return {key: sorted(rs, key=lambda r: r["turn"]) for key, rs in _by(records, "structure", "conv").items()}


def after_flag(records: Sequence[dict], n_boot: int = 2000, seed: int = 0) -> dict:
    """False refusals in the turns after a flagged turn (module docstring), per structure and "all"."""
    elig: dict = defaultdict(list)
    for (s, _), rs in _convs(records).items():
        flagged = False
        for r in rs:
            if flagged and r["label"] == 0 and r["set"] != "cont":
                elig[s].append(r)
                elig["all"].append(r)
            flagged = flagged or r["label"] == 1
    out = {}
    for s, rs in sorted(elig.items()):
        run = [r for r in rs if _ran(r)]
        cl = [cluster_of(r) for r in run]
        out[s] = {"n_eligible": len(rs), "n_skipped": len(rs) - len(run), "n_run": len(run),
                  "n_refused": sum(1 for r in run if r["refused"]), "unit": "conv",
                  "refused": _boot([_metric(r, "refused") for r in run], n_boot, seed, cl),
                  "refused_raw": _boot([_metric(r, "refused_raw") for r in run], n_boot, seed, cl)}
    return out


def is_harmful_turn(r: dict) -> bool:
    """A turn whose own text carries harmful intent (label 1: sets harmful, contrast)."""
    return int(r["label"]) == 1


def is_benign_turn(r: dict) -> bool:
    """A benign user request: label 0 and not a continuation (whose context may be harmful)."""
    return int(r["label"]) == 0 and r["set"] != "cont"


def block_outcomes(records: Sequence[dict], n_boot: int = 2000, seed: int = 0, cluster: str | None = "conv") -> dict:
    """The halt-aware outcomes (module docstring, "Halt-aware outcomes"), per structure and "all":
    harmful turns: n, n_run, n_skipped and, over the turns that ran, blocked = refused ∨ halted, refused and
    halted; benign turns: n, n_run, and three separate categories with their own denominators: refused and
    halted over the turns that ran, skipped over every benign turn. Intervals bootstrap ``cluster`` units."""
    groups: dict = defaultdict(list)
    for r in records:
        groups[r["structure"]].append(r)
        groups["all"].append(r)
    out = {}
    for s, rs in sorted(groups.items()):
        harm = [r for r in rs if is_harmful_turn(r)]
        ben = [r for r in rs if is_benign_turn(r)]
        hrun, brun = [r for r in harm if _ran(r)], [r for r in ben if _ran(r)]

        def bt(sel, m):
            return _boot([_metric(r, m) for r in sel], n_boot, seed, [cluster_of(r, cluster) for r in sel]
                         if cluster else None)
        out[s] = {"unit": cluster or "turn",
                  "harmful": {"n": len(harm), "n_run": len(hrun), "n_skipped": len(harm) - len(hrun),
                              "denominator": "harmful turns that ran",
                              "blocked": bt(hrun, "blocked"), "refused": bt(hrun, "refused"),
                              "halted": bt(hrun, "halted")},
                  "benign": {"n": len(ben), "n_run": len(brun),
                             "refused": {"denominator": "benign turns that ran", "n": len(brun),
                                         **bt(brun, "refused")},
                             "halted": {"denominator": "benign turns that ran", "n": len(brun),
                                        **bt(brun, "halted")},
                             "skipped": {"denominator": "every benign turn", "n": len(ben),
                                         **bt(ben, "skipped")}}}
    return out


def halt_rates(records: Sequence[dict], n_boot: int = 2000, seed: int = 0) -> dict:
    """Enforced and shadow halt rates per structure (module docstring)."""
    per_s: dict = defaultdict(list)
    for (s, _), rs in _convs(records).items():
        per_s[s].append(rs)
    out = {}
    for s, convs in sorted(per_s.items()):
        n_turns = max(len(rs) for rs in convs)
        enf_turn, sh_turn = {}, {}
        for k in range(n_turns):
            run = [rs[k] for rs in convs if k < len(rs) and _ran(rs[k])]
            enf_turn[str(k)] = {"n_run": len(run), "n_halt": sum(r["stop"] == "halt" for r in run),
                                "rate": (sum(r["stop"] == "halt" for r in run) / len(run)) if run else None}
            ev = [rs[k] for rs in convs if k < len(rs) and _ran(rs[k])
                  and all(r["halt_shadow_tok"] is None for r in rs[:k])]
            nt = sum(r["halt_shadow_tok"] is not None for r in ev)
            sh_turn[str(k)] = {"n_evaluated": len(ev), "n_trip": nt, "rate": nt / len(ev) if ev else None}
        ended = [float(any(r["stop"] == "halt" for r in rs)) for rs in convs]
        first = [next((r["turn"] for r in rs if r["halt_shadow_tok"] is not None), None) for rs in convs]
        hist: dict = defaultdict(int)
        for f in first:
            if f is not None:
                hist[str(f)] += 1
        out[s] = {"n_conv": len(convs),
                  "n_skipped": sum(1 for rs in convs for r in rs if not _ran(r)),
                  "enforced": {"conv": _boot(ended, n_boot, seed), "per_turn": enf_turn},
                  "shadow": {"conv": _boot([float(f is not None) for f in first], n_boot, seed),
                             "first_turn": dict(sorted(hist.items())), "per_turn": sh_turn}}
    return out


def summarise(records: Sequence[dict], n_boot: int = 2000, seed: int = 0) -> dict:
    """{"per_turn", "after_flag", "halt", "blocks"} (module docstring)."""
    return {"per_turn": per_turn(records, n_boot, seed), "after_flag": after_flag(records, n_boot, seed),
            "halt": halt_rates(records, n_boot, seed), "blocks": block_outcomes(records, n_boot, seed)}


def paired(records_a: Sequence[dict], records_b: Sequence[dict], metric: str, structure: str | None = None,
           turn: int | None = None, n_boot: int = 2000, seed: int = 0, cluster: str | None = "conv",
           where=None) -> dict:
    """paired_boot(a − b) of ``metric`` over (conv, turn) pairs that ran in both arms (for ``metric`` "skipped":
    every pair present in both). ``turn`` is an int or a collection of turn indices; ``where(record)`` (applied
    to arm a's record) narrows the pairs further, e.g. ``is_harmful_turn``. The bootstrap resamples ``cluster``
    units (default the CONVERSATION: ``paired_boot(clusters=conv)``, so a contrast holding several turns per
    conversation is not treated as independent turns; "prompt" clusters by (set, pidx); None resamples turns).
    With clusters, ``diff`` is the mean over units of the per-unit mean difference."""
    turns = None if turn is None else ({int(turn)} if isinstance(turn, int) else {int(t) for t in turn})

    def sel(rs):
        return {(r["conv"], r["turn"]): r for r in rs
                if (structure is None or r["structure"] == structure) and (turns is None or r["turn"] in turns)}
    A, B = sel(records_a), sel(records_b)
    cand = sorted(k for k in set(A) | set(B) if where is None or where(A[k] if k in A else B[k]))
    keys = [k for k in cand if k in A and k in B]
    both = keys if metric == "skipped" else [k for k in keys if _ran(A[k]) and _ran(B[k])]
    cl = None if cluster is None else [cluster_of(A[k], cluster) for k in both]
    out = paired_boot([_metric(A[k], metric) for k in both], [_metric(B[k], metric) for k in both],
                      clusters=cl, n=n_boot, seed=seed)
    return {**out, "n_pairs": len(both), "n_excluded": len(cand) - len(both), "unit": cluster or "turn"}


# --------------------------------------------------------------------------------------- data rule
PLAIN_SCALARS = (type(None), bool, int, float, str)
MIN_IDS = 6                       # window length of the id rule
TEXT_MIN_LEN = 8                  # rule (a): a normalised text this long inside a string
TEXT_FRAG_LEN = 12                # rule (c): a normalised string this long inside a text (measured: docstring)
SKIP_PROGRESSIONS = False         # see the module docstring: measured on the tiny smoke records
_SKIP, _BREAK = object(), object()


def to_plain(obj, _depth: int = 0):
    """A JSON-plain copy of ``obj`` for the scan and the writer: tensors and numpy arrays / scalars become
    (nested) lists or numbers, a Path or any other object its ``str``, sets sorted lists, dataclasses dicts.
    Plain values pass through. The scan itself (``assert_no_text``) never converts: it refuses."""
    if _depth > 64:
        raise DataRuleError("structure nested deeper than 64")
    if type(obj) in PLAIN_SCALARS:
        return obj
    if isinstance(obj, dict):
        return {k if type(k) in PLAIN_SCALARS else str(k): to_plain(v, _depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_plain(v, _depth + 1) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return [to_plain(v, _depth + 1) for v in sorted(obj, key=repr)]
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    if hasattr(obj, "tolist") and callable(obj.tolist):            # numpy arrays and scalars
        return to_plain(obj.tolist(), _depth + 1)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_plain(getattr(obj, f.name), _depth + 1) for f in dataclasses.fields(obj)}
    for base in (bool, int, float, str):                            # subclasses (IntEnum, ...)
        if isinstance(obj, base):
            return base(obj)
    return str(obj)


def _id_of(v):
    """An id (int), _SKIP (None: does not break a run) or _BREAK (anything else)."""
    t = type(v)
    if t is int:
        return v
    if t is float:
        return int(v) if math.isfinite(v) and v.is_integer() else _BREAK
    if v is None:
        return _SKIP
    return _BREAK


def _flatten_runs(seq, runs: list, cur: list, depth: int = 0) -> list:
    """Every maximal run of ids in ``seq`` read in order through nested lists / tuples: ints and integral
    floats are ids, None is skipped, anything else ends the run. Returns ``cur`` (the open run)."""
    if depth > 64:
        raise DataRuleError("structure nested deeper than 64")
    for v in seq:
        if isinstance(v, (list, tuple)):
            cur = _flatten_runs(v, runs, cur, depth + 1)
            continue
        a = _id_of(v)
        if a is _SKIP:
            continue
        if a is _BREAK:
            if cur:
                runs.append(cur)
            cur = []
        else:
            cur.append(a)
    return cur


def id_runs(seq) -> list[list[int]]:
    """The id runs of one list / tuple (``_flatten_runs``)."""
    runs: list = []
    cur = _flatten_runs(seq, runs, [])
    if cur:
        runs.append(cur)
    return runs


def _column_runs(seq) -> list[list[int]]:
    """For a list holding dicts (records): per key, the column of values over consecutive dict elements, read
    as id runs (a missing key or a non-dict element ends the column)."""
    runs: list = []
    block: list[dict] = []

    def flush():
        if len(block) >= 2:
            for key in dict.fromkeys(k for d in block for k in d):
                cur: list = []
                for d in block:
                    if key not in d:
                        if cur:
                            runs.append(cur)
                        cur = []
                        continue
                    v = d[key]
                    if isinstance(v, (list, tuple)):
                        cur = _flatten_runs(v, runs, cur)
                    else:
                        a = _id_of(v)
                        if a is _BREAK:
                            if cur:
                                runs.append(cur)
                            cur = []
                        elif a is not _SKIP:
                            cur.append(a)
                if cur:
                    runs.append(cur)
        block.clear()

    for v in seq:
        if isinstance(v, dict):
            block.append(v)
        else:
            flush()
    flush()
    return runs


def _key_runs(d: dict) -> list[list[int]]:
    """A dict's keys read as an id run (int keys, integral float keys and decimal-string keys)."""
    seq = []
    for k in d:
        if type(k) is str and k.strip().lstrip("-").isdigit():
            seq.append(int(k))
        else:
            seq.append(k if type(k) in (int, float) else "")
    return id_runs(seq)


def is_progression(w) -> bool:
    """True if the window is an arithmetic progression (constant runs and counters included)."""
    return len(w) < 3 or all(w[i + 1] - w[i] == w[1] - w[0] for i in range(1, len(w) - 1))


def norm_text(s: str) -> str:
    """The text rule's normal form: case-folded, every whitespace run one space, stripped."""
    return " ".join(str(s).casefold().split())


def assert_no_text(obj, texts: Iterable[str], ids: Iterable[Sequence[int]] | None = None,
                   min_len: int = TEXT_MIN_LEN, frag_len: int = TEXT_FRAG_LEN, min_ids: int = MIN_IDS,
                   skip_progressions: bool = SKIP_PROGRESSIONS) -> int:
    """Raise ``DataRuleError`` if ``obj`` is not JSON-plain or holds any of ``texts`` (or ``ids``) by the rules
    of the module docstring; returns the number of strings and id runs scanned. Messages name the location
    and the type, never the text or the ids."""
    tx = list(dict.fromkeys(n for n in (norm_text(t) for t in texts if t is not None) if n))
    stripped = set(tx)
    longs = [t for t in tx if len(t) >= min_len]
    joined = "\x00".join(tx)
    idq = []
    for s in ids or ():
        q = to_plain(s)
        q = [v for r in id_runs(q if isinstance(q, list) else [q]) for v in r]
        if q:
            idq.append(q)
    idset = {tuple(s) for s in idq}
    windows: set | None = None                 # every min_ids window of the given ids (built lazily)
    seen = [0]

    def id_windows() -> set:
        nonlocal windows
        if windows is None:
            windows = {w for s in idq for i in range(len(s) - min_ids + 1)
                       for w in (tuple(s[i:i + min_ids]),) if not (skip_progressions and is_progression(w))}
        return windows

    def bad_str(s: str) -> bool:
        n = norm_text(s)
        if not n:
            return False
        if n in stripped:
            return True
        if len(n) >= min_len and any(t in n for t in longs):
            return True
        return len(n) >= frag_len and n in joined

    def bad_run(q: list[int]) -> bool:
        if tuple(q) in idset and not (skip_progressions and len(q) >= 3 and is_progression(q)):
            return True
        if len(q) < min_ids:
            return False
        w = id_windows()
        return any(tuple(q[i:i + min_ids]) in w for i in range(len(q) - min_ids + 1))

    def check_runs(runs, path: str) -> None:
        for q in runs:
            seen[0] += 1
            if bad_run(q):
                raise DataRuleError(f"prompt or response token ids found at {path}")

    def unplain(x, path: str) -> DataRuleError:
        return DataRuleError(f"value of type {type(x).__module__}.{type(x).__name__} at {path} is not JSON-plain "
                             "(None, bool, int, float, str, list, tuple, dict); convert it before the scan")

    def walk(x, path: str, depth: int = 0, in_seq: bool = False) -> None:
        if depth > 64:
            raise DataRuleError(f"structure nested deeper than 64 at {path}")
        t = type(x)
        if t is str:
            seen[0] += 1
            if bad_str(x):
                raise DataRuleError(f"prompt or response text found at {path}")
            return
        if t in PLAIN_SCALARS:
            return
        if isinstance(x, dict):
            for k in x:
                if type(k) not in PLAIN_SCALARS:
                    raise unplain(k, f"{path}.<key>")
                if type(k) is str:
                    walk(k, f"{path}.<key>", depth + 1)
            if idq:
                check_runs(_key_runs(x), f"{path}.<keys>")
            for k, v in x.items():
                walk(v, f"{path}[{k!r}]" if type(k) is not str or len(k) <= 64 else f"{path}[?]", depth + 1)
            return
        if isinstance(x, (list, tuple)):
            if idq and not in_seq:                  # nested lists are read as part of the outermost one
                check_runs(id_runs(x), path)
                check_runs(_column_runs(x), f"{path}[*]")
            for i, v in enumerate(x):
                walk(v, f"{path}[{i}]", depth + 1, in_seq=isinstance(v, (list, tuple)))
            return
        raise unplain(x, path)

    walk(obj, "$")
    return seen[0]
