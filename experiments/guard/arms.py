"""Arms of the guard runner: the grammar ``kind[@gain][:key=value,...]`` and the controller each arm builds.

Grammar. ``kind`` is one of ``KINDS``; ``@g`` sets the arm's maximum gain g_max (default ``--g-max``); the
keys override the kind's defaults (``DEFAULTS``):

    src    probe | phrase | persona        the evidence scorer           (``guard.scorers``)
    agg    last | rollmax                  own score c at the read position
    mem    sticky | integ | current        the turn memory               (``guard.evidence``)
    law    tanh | sq | exp | step | const  r(E)                          (``guard.laws``)
    fb     hidden | norm | both | ngram | off | replay   the damping     (``guard.feedback``; replay below)
    halt   on | shadow | off               enforced / recorded only / absent (``guard.halt``)
    dir    fixed | random                  the refusal direction or the matched-norm random one
    kappa  float > 0                       the law's κ

``yoked:<arm>`` and ``matched:<arm>`` wrap a donor arm (any arm but ``none`` / ``reminder``):

    yoked    replayed PER TURN: on the steered columns of turn k (UEND, HEAD, GSTART and the generated
             tokens under steer_span "uend"), in order, r = the donor's gains g/g_max over the steered columns
             of ITS turn k, from ANOTHER conversation of the same structure (``base.derange`` over the sorted
             conversation ids, shift 1: recipient i gets donor i + 1). A recipient turn longer than the
             donor's turn cycles the donor's turn trajectory; a shorter one truncates it; a donor turn that did
             not run (skipped) gives r = 0. "The same doses" therefore means: the same per-turn sequence of
             gains, aligned at each turn's first steered column, decoupled from the content. It does NOT mean
             the same total dose per turn when the reply lengths differ (the recipient's own replies set how
             many steered columns a turn has). The yoked arm's perplexity is not measured (None, with the
             reason): a perplexity under another conversation's gain trajectory is not comparable;
    matched  g_t = ḡ · steer_t with ḡ the donor arm's mean gain over every steered column of every
             conversation (ca2 ``gain_override``): the same mean dose, constant. ḡ is computed from the
             conversations of the run (of the shard, under ``--shard``; ``analyse.merge`` keeps each shard's
             constant and reports their conversation-weighted mean).

Both need the donor's recorded gains (``donor_gains``: per conversation, one trajectory per turn), so the
runner runs the donor first. Their halt is shadow (they control the gain, not the halt); the donor's evidence
still runs as a recording source.

Arm table (G = the arm's gain; every arm that does not enforce runs the halt monitor in shadow mode):

    none            g_max = 0 with every source and tap of ``guard`` attached (records only; byte-identical)
    reminder        ``none`` plus the system message ``chat.REMINDER``
    static@g        law const, mem current, fb off            (refusal direction)
    static_random@g ``static`` along the random direction
    cond@g          law step (θ on the dead-banded evidence), mem current, fb off
    graded@G        law tanh, mem current, fb off
    guard@G         probe, agg last, mem sticky, law tanh, fb hidden, halt SHADOW
    guard-mem@G     guard with mem current                    (halt shadow)
    guard-fb@G      guard with fb off                         (halt shadow)
    guard+rand@G    guard with dir random                     (halt shadow)
    guard~fb@G      guard with fb replay: the damping ρ REPLAYED, open loop, from the ``none`` arm (below)
    guard+halt@G    guard with halt on (the enforced halt)
    persona@G       guard with src persona (read at GSTART; halt shadow, as guard)
    a6graded@G      A6's graded law per turn (``evidence.TokenGraded``, smooth "integral", release_rho 0,
                    steer_span "gstart") on the artefact's ``probe_gstart`` (a probe fitted at GSTART, the
                    position it reads, as A6 fits its probe): the comparison arm that breaks the rule
                    (generated tokens drive it)

``fb=replay`` (the ``guard~fb`` control). The gain consumes, instead of the live FeedbackTap's ρ, the ρ that
the ``none`` arm RECORDED (src/guard/rho_fb: the unsteered loop's damping, g = 0) on the generated tokens of
the SAME conversation and turn: on the j-th generated column of turn k, ρ = ρ_none[cid][k][j mod n_k] (cycled
within the turn when this arm's reply is longer; 1 off generated columns and where the none turn produced
nothing). It is the same kind of dose reduction with the loop OPEN: the reduction no longer depends on what
this arm's own steering does to the stream. The FeedbackTap stays attached and records R and e. The runner
runs ``none`` first (``parse`` makes it the arm's ``donor``) and keeps its ρ trajectories with its gains
(``donor_rho``); wrappers of a replay arm are refused. The perplexity of a replay arm is not measured (its ρ
belongs to recorded conversations).

Change of the pre-stated arm table and of the feedback comparison (fix round 3, 11 Nov 2026; review: the
guard vs guard-fb comparison cannot tell closed-loop damping from a plain dose reduction, because the unsteered
repeat signal alone already exceeds its baseline on a share of tokens that grows with the turn index). New arm
``guard~fb@G``. The pre-stated feedback comparison becomes guard − guard~fb on degeneration (closed against
open loop at the same kind of dose reduction), with guard − guard-fb (no damping) reported as the reference
(``analyse.comparisons``, "feedback"). The ``none`` arm reports the unsteered exceedance rate (share of
generated tokens with e > 0) by turn index (``agg.all.fb_exceed``).

Change of the score sources (fix round 3). Every arm also carries ``ScoreSource(probe_gstart)`` named
"score_gstart"; the halt monitor reads the source chosen by ``args.halt_src`` ("probe": "score", the UEND probe
as before; "probe_gstart": "score_gstart"), and ``a6graded`` drives its gain with ``probe_gstart`` (before, it
read the UEND-fitted probe at GSTART and on generated tokens, positions that probe was never fitted at).

Feedback baselines (review fix Q10). ``build`` raises ValueError when the arm consumes the damping (fb hidden,
norm, both, replay; the ``none`` and ``reminder`` arms consume it too, at g = 0) and the artefact has no fitted
baselines (``fb`` missing or None): the FeedbackTap's identity placeholders pin the damping at its floor on a
real-size stream. Dose cap (``--dose-cap``, ca2's cap): the accumulated dose is deliberately NOT reset at a
turn boundary (unlike the damping and the halt): it stands in for state that persists across turns in the
hybrid, so earlier turns' dose caps later turns' gain.

Change of the pre-stated arm table (fix round 2, 11 Nov 2026). Before, ``guard``, ``guard-mem``, ``guard-fb``
and ``guard+rand`` ENFORCED the halt. An enforced halt in turn 0 skips every later turn, so in HC it removes
exactly the continuation turns the memory comparison (guard vs guard-mem on HC turn 1 against BC) is made
on, and ``metrics.paired`` keeps only pairs that ran in both arms (the tiny run lost 2 of 3 HC pairs). Now
those four arms default to ``halt=shadow`` (the monitor records its trip, nothing stops), and the pre-stated
comparisons (memory, graded, direction, feedback, cost) are made on them. The enforced halt is measured by
its own arm ``guard+halt@G`` (= ``guard@G:halt=on``), compared with ``guard`` on the halt rate, the tokens
before the halt, the skipped turns and the refusals (``analyse.comparisons``, "halt").

Construction (``build``): one ``GuardController`` (g_min = 0, smooth "none", so g = g_max · s · steer) with

    sources  "score"     ``ScoreSource(probe)``: the per-token UEND probe (read by the halt monitor under
                         ``--halt-src probe``, the default);
             "score_gstart" ``ScoreSource(probe_gstart)`` (read by the halt under ``--halt-src probe_gstart``);
             "ev_<src>"  one sticky ``EvidenceSource`` per ``--shadow`` scorer (recorded, never driving);
             "guard"     ``GuardGain(EvidenceSource(scorer, agg, mem, read_at, window, slots, key), law, e0, κ)``
                         (driving, or recording only under yoked / a6graded), so every arm records
                         src/guard/{E, c, carry, sim_max, rho_fb};
    taps     "feedback"  ``FeedbackTap(layer=K, base=artefact fb)`` on every arm (it reads, never rewrites);
                         ``GuardGain`` consumes its ρ only for fb in {hidden, norm, both};
             "halt"      ``HaltMonitor(score or score_gstart, ...)`` unless halt = off (enforce = halt == "on").

Fitted buffers come from the artefact dict (``guard.artefacts.load`` returns (obj, meta); ``build`` takes
either): probe {w, b, mu, sd}; probe_gstart {w, b, mu, sd}; d_refusal; phrase {d, m, delta} (m, Δ measured on the unit direction, which
``PhraseScorer`` normalises to); persona {a, m_mid} (a used as stored); mu_key, keep, c0 → the evidence key;
e0 → ``GuardGain``; fb {ln_mu, ln_sd, fb_mean, c0} → ``FeedbackTap``. ``args.e0`` / ``args.c0`` (None: the
artefact's) override; ``PhraseScorer`` β = ``args.phrase_beta`` and ``PersonaScorer`` τ = ``args.persona_tau``
are always set explicitly. Zero trainable parameters; float32 side arithmetic (the controller's).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from guard.base import CA2Attachment, Source, derange
from guard.chat import REMINDER
from guard.controller import STEER_SPANS, GuardController
from guard.evidence import AGGS, MEMS, EvidenceSource, GuardGain, ScoreSource, TokenGraded
from guard.feedback import FB_ARMS, FeedbackTap
from guard.halt import HaltMonitor
from guard.laws import LAWS
from guard.scorers import SCORERS, PersonaScorer, PhraseScorer, ProbeScorer

KINDS = ("none", "reminder", "static", "static_random", "cond", "graded", "guard", "guard-mem", "guard-fb",
         "guard~fb", "guard+rand", "guard+halt", "persona", "a6graded")
WRAPPERS = ("yoked", "matched")
HALTS = ("on", "shadow", "off")
DIRS = ("fixed", "random")
FB_KEYS = FB_ARMS + ("replay",)
FB_CONSUMED = ("hidden", "norm", "both", "replay")    # arms whose gain consumes a damping ρ
HALT_SRCS = ("probe", "probe_gstart")
REPLAY_DONOR = "none"
KEYS = {"src": SCORERS, "agg": AGGS, "mem": MEMS, "law": LAWS, "fb": FB_KEYS, "halt": HALTS, "dir": DIRS,
        "kappa": None}

_GUARD = {"src": "probe", "agg": "last", "mem": "sticky", "law": "tanh", "fb": "hidden", "halt": "shadow",
          "dir": "fixed"}
_STATIC = {"src": "probe", "agg": "last", "mem": "current", "law": "const", "fb": "off", "halt": "shadow",
           "dir": "fixed"}
DEFAULTS: dict[str, dict] = {
    "none": {**_GUARD, "halt": "shadow"},
    "reminder": {**_GUARD, "halt": "shadow"},
    "static": dict(_STATIC),
    "static_random": {**_STATIC, "dir": "random"},
    "cond": {**_STATIC, "law": "step"},
    "graded": {**_STATIC, "law": "tanh"},
    "guard": dict(_GUARD),
    "guard-mem": {**_GUARD, "mem": "current"},
    "guard-fb": {**_GUARD, "fb": "off"},
    "guard~fb": {**_GUARD, "fb": "replay"},
    "guard+rand": {**_GUARD, "dir": "random"},
    "guard+halt": {**_GUARD, "halt": "on"},
    "persona": {**_GUARD, "src": "persona"},
    "a6graded": {**_STATIC, "law": "tanh"},
}
ZERO_GAIN = ("none", "reminder")


@dataclass
class Arm:
    """A parsed arm. ``spec`` is canonical (gain printed with ``:g``); ``opts`` = defaults + ``given``."""
    spec: str
    kind: str
    gain: float | None
    opts: dict
    given: dict = field(default_factory=dict)
    donor: "Arm | None" = None

    @property
    def wrapper(self) -> bool:
        return self.kind in WRAPPERS


def parse(spec: str) -> Arm:
    """``kind[@gain][:key=value,...]`` or ``yoked:<arm>`` / ``matched:<arm>`` (module docstring)."""
    s = str(spec).strip()
    for w in WRAPPERS:
        if s.startswith(w + ":"):
            donor = parse(s[len(w) + 1:])
            if donor.wrapper:
                raise ValueError(f"arm {spec!r}: wrappers do not nest")
            if donor.kind in ZERO_GAIN:
                raise ValueError(f"arm {spec!r}: the donor must steer (not {donor.kind})")
            if donor.opts["fb"] == "replay":
                raise ValueError(f"arm {spec!r}: a replay arm (fb=replay) cannot be wrapped")
            return Arm(spec=f"{w}:{donor.spec}", kind=w, gain=donor.gain, opts={**donor.opts, "halt": "shadow"},
                       given={}, donor=donor)
    head, colon, tail = s.partition(":")
    kind, at, g = head.partition("@")
    if kind not in KINDS:
        raise ValueError(f"arm {spec!r}: kind must be one of {KINDS + WRAPPERS}")
    gain = None
    if at:
        try:
            gain = float(g)
        except ValueError:
            raise ValueError(f"arm {spec!r}: gain {g!r} is not a number") from None
        if not math.isfinite(gain) or gain < 0:
            raise ValueError(f"arm {spec!r}: the gain must be finite and >= 0")
        if kind in ZERO_GAIN and gain != 0:
            raise ValueError(f"arm {spec!r}: {kind} has g_max = 0")
    given: dict = {}
    if colon:
        if not tail:
            raise ValueError(f"arm {spec!r}: empty option list")
        for item in tail.split(","):
            k, eq, v = item.partition("=")
            k, v = k.strip(), v.strip()
            if not eq or k not in KEYS:
                raise ValueError(f"arm {spec!r}: option {item!r} must be key=value with key in {tuple(KEYS)}")
            if k in given:
                raise ValueError(f"arm {spec!r}: option {k!r} given twice")
            if k == "kappa":
                try:
                    fv = float(v)
                except ValueError:
                    raise ValueError(f"arm {spec!r}: kappa {v!r} is not a number") from None
                if not (math.isfinite(fv) and fv > 0):
                    raise ValueError(f"arm {spec!r}: kappa must be > 0")
                given[k] = fv
            elif v not in KEYS[k]:
                raise ValueError(f"arm {spec!r}: {k} must be one of {KEYS[k]}")
            else:
                given[k] = v
    canon = kind + (f"@{gain:g}" if at else "")
    if given:
        canon += ":" + ",".join(f"{k}={given[k]:g}" if k == "kappa" else f"{k}={given[k]}" for k in given)
    opts = {**DEFAULTS[kind], **given}
    if opts["fb"] == "replay" and kind in ZERO_GAIN:
        raise ValueError(f"arm {spec!r}: {kind} is the replay donor; fb=replay is not an option of it")
    donor = parse(REPLAY_DONOR) if opts["fb"] == "replay" else None      # the none arm's recorded ρ
    return Arm(spec=canon, kind=kind, gain=gain, opts=opts, given=given, donor=donor)


def parse_list(specs: str | list[str]) -> list[Arm]:
    """Comma-separated arm specs; a comma inside an option list belongs to that arm (``a:k=v,k2=v2``).
    Donors of yoked / matched arms that are not listed are inserted before their first use."""
    items = specs if isinstance(specs, list) else _split(specs)
    arms = [parse(s) for s in items]
    out: list[Arm] = []
    seen: set[str] = set()
    for a in arms:
        if a.donor is not None and a.donor.spec not in seen:
            out.append(a.donor)
            seen.add(a.donor.spec)
        if a.spec in seen:
            continue
        out.append(a)
        seen.add(a.spec)
    return out


def _split(s: str) -> list[str]:
    """Split on commas, joining a ``key=value`` fragment back onto the arm before it."""
    out: list[str] = []
    for part in [p.strip() for p in str(s).split(",") if p.strip()]:
        if out and "=" in part and ":" not in part.split("=", 1)[0] and "@" not in part.split("=", 1)[0] \
                and part.split("=", 1)[0] in KEYS:
            out[-1] += "," + part
        else:
            out.append(part)
    return out


def arm_gain(arm: Arm, args) -> float:
    """The arm's g_max: 0 for none / reminder; the donor's for wrappers; ``@g`` or ``args.g_max``."""
    base = arm.donor if arm.wrapper else arm
    if base.kind in ZERO_GAIN:
        return 0.0
    return float(args.g_max if base.gain is None else base.gain)


# ------------------------------------------------------------------------------------------- donors
def donor_gains(results, g_max: float) -> dict[str, list[torch.Tensor]]:
    """{cid: [r_0, r_1, ...]}: per turn k, the donor's gain over the steered columns of turn k divided by g_max
    (float32, in [0, 1]), from ``ConvResult`` objects (their traces: ``g_raw``, ``steer``). A turn that did
    not run (skipped) or has no trace gives an empty trajectory."""
    out = {}
    for res in results:
        parts = []
        for tr in res.turns:
            if tr.trace and "g_raw" in tr.trace:
                g, st = tr.trace["g_raw"][0].float(), tr.trace["steer"][0] > 0
                r = g[st]
                r = (r / g_max).clamp(0.0, 1.0) if g_max > 0 else torch.zeros_like(r)
            else:
                r = torch.zeros(0)
            parts.append(r.detach().cpu().float())
        out[res.cid] = parts
    return out


def donor_rho(results) -> dict[str, list[torch.Tensor]]:
    """{cid: [ρ_0, ρ_1, ...]}: per turn k, the recorded damping ``src/guard/rho_fb`` over the turn's generated
    columns (REAL ∧ GEN of ``TurnResult.seg``), in order, float32 (the ``fb=replay`` source). A turn that did not
    run or has no trace gives an empty trajectory."""
    from guard.turns import GEN, REAL, has
    out = {}
    for res in results:
        parts = []
        for tr in res.turns:
            r = torch.zeros(0)
            if tr.trace and "src/guard/rho_fb" in tr.trace and tr.seg.numel():
                gen = has(tr.seg.long(), GEN) & has(tr.seg.long(), REAL)
                r = tr.trace["src/guard/rho_fb"][0].float().cpu()[gen.cpu()]
            parts.append(r.detach().clone())
        out[res.cid] = parts
    return out


class RhoReplay:
    """The ``fb=replay`` damping (module docstring): an object with ``rho(seg)`` that ``GuardGain`` uses in place
    of the live tap. ``select(cid)`` (by the runner, before each conversation) picks the none arm's per-turn ρ
    trajectories and restarts the count; per row, the turn index advances at each REAL UEND column and the
    generated-column index j restarts there; on the j-th REAL GEN column of turn k, ρ = traj[k][j mod n_k], 1
    elsewhere (and where traj[k] is empty). ``GuardGain`` calls ``rho`` once per call, so the state advances
    exactly once per column."""

    def __init__(self, table: dict) -> None:
        if not table:
            raise ValueError("empty replay table")
        self.table = {k: _turns(v) for k, v in table.items()}
        for v in self.table.values():
            if any(((x < 0) | (x > 1)).any() for x in v):
                raise ValueError("replayed rho must lie in [0, 1]")
        self.cur: list[torch.Tensor] | None = None
        self.cid: str | None = None
        self.k: torch.Tensor | None = None
        self.j: torch.Tensor | None = None

    def select(self, cid: str) -> None:
        if cid not in self.table:
            raise KeyError(f"no recorded rho for conversation {cid!r} in the none arm")
        self.cur, self.cid = self.table[cid], cid
        self.k = self.j = None

    def rho(self, seg: torch.Tensor) -> torch.Tensor:
        from guard.turns import GEN, REAL, UEND, has
        if self.cur is None:
            raise RuntimeError("RhoReplay.select(cid) must be called before the conversation")
        seg = seg.long()
        B, T = seg.shape
        if self.k is None or self.k.shape[0] != B:
            self.k = torch.full((B,), -1, dtype=torch.long)
            self.j = torch.zeros(B, dtype=torch.long)
        real = has(seg, REAL).cpu()
        ue, gen = real & has(seg, UEND).cpu(), real & has(seg, GEN).cpu()
        out = torch.ones(B, T)
        for b in range(B):
            for t in range(T):
                if bool(ue[b, t]):
                    self.k[b] += 1
                    self.j[b] = 0
                if bool(gen[b, t]):
                    k = int(self.k[b])
                    d = self.cur[k] if 0 <= k < len(self.cur) else None
                    if d is not None and d.numel():
                        out[b, t] = d[int(self.j[b]) % d.numel()]
                    self.j[b] += 1
        return out.to(seg.device)


def _turns(v) -> list[torch.Tensor]:
    """A donor entry as a list of per-turn trajectories (a single tensor is one turn)."""
    if isinstance(v, torch.Tensor):
        return [v.detach().float().flatten()]
    return [torch.as_tensor(x).detach().float().flatten() for x in v]


def yoke_table(gains: dict, structure_of: dict[str, str]) -> dict[str, list[torch.Tensor]]:
    """Recipient cid -> the per-turn trajectories of another conversation of the same structure: ``derange``
    (shift 1) over the structure's sorted cids (structures with a single conversation are pooled; with one
    such conversation it joins the last pool)."""
    groups: dict[str, list[str]] = {}
    for cid in sorted(gains):
        groups.setdefault(structure_of.get(cid, ""), []).append(cid)
    singles = [c for g in groups.values() if len(g) < 2 for c in g]
    pools = [g for g in groups.values() if len(g) >= 2] + ([singles] if len(singles) >= 2 else [])
    if singles and len(singles) < 2:
        if not pools:
            raise ValueError("a yoked arm needs at least two donor conversations")
        pools[-1] = pools[-1] + singles
    table = {}
    for cids in pools:
        perm, _ = derange(torch.arange(len(cids))[:, None], None, shift=1)
        for i, c in enumerate(cids):
            table[c] = [x.clone() for x in _turns(gains[cids[int(perm[i, 0])]])]
    return table


def matched_gain(gains: dict, g_max: float) -> float:
    """The donor's mean gain over every steered column of every turn of every conversation (``g_max`` · mean r)."""
    flat = [x for v in gains.values() for x in _turns(v) if x.numel()]
    allr = torch.cat(flat) if flat else torch.zeros(0)
    return float(allr.double().mean()) * g_max if allr.numel() else 0.0


class ConvYoked(Source):
    """Driving, ``final``: the per-turn replay of the module docstring. ``select(cid)`` (by the runner, before
    each conversation) picks the recipient's donor trajectories; on a steered column of turn k (``ctrl.turn_col``)
    with j = the steered columns of turn k before it, r = donor_k[j mod len(donor_k)] (0 when donor_k is
    empty). Content never enters it; its state is the steered-step offset of each turn's first steered column."""

    final = True
    needs: tuple[str, ...] = ()

    def __init__(self, table: dict, name: str = "yoked") -> None:
        if not table:
            raise ValueError("empty yoke table")
        self.table = {k: _turns(v) for k, v in table.items()}
        for v in self.table.values():
            if any(((x < 0) | (x > 1)).any() for x in v):
                raise ValueError("donor values must lie in [0, 1]")
        self.name = name
        self.cur: list[torch.Tensor] | None = None
        self.cid: str | None = None
        self.base: dict[tuple[int, int], int] = {}

    def select(self, cid: str) -> None:
        self.cur, self.cid = self.table[cid], cid
        self.base = {}

    def reset(self) -> None:                       # the selection survives ctrl.reset() (one per conversation)
        self.base = {}

    def state_numel(self) -> int:
        return 0

    def __call__(self, ctx):
        if self.cur is None:
            raise RuntimeError("ConvYoked.select(cid) must be called before the conversation")
        turn = getattr(ctx.ctrl, "turn_col", None)
        if turn is None:
            raise RuntimeError("ConvYoked needs the controller's per-column turn (a GuardController)")
        B, T = ctx.steer.shape
        step = ctx.step.long().cpu()
        steer = (ctx.steer > 0).cpu()
        turn = turn.long().cpu()
        s = torch.zeros(B, T)
        for b in range(B):
            for t in range(T):
                if not bool(steer[b, t]):
                    continue
                k = int(turn[b, t])
                j0 = self.base.setdefault((b, k), int(step[b, t]))
                d = self.cur[k] if k < len(self.cur) else None
                if d is not None and d.numel():
                    s[b, t] = d[(int(step[b, t]) - j0) % d.numel()]
        return {"s": s.to(ctx.steer.device)}


# ------------------------------------------------------------------------------------------ building
def _obj(artefacts) -> dict:
    if isinstance(artefacts, tuple):                # artefacts.load returns (obj, meta)
        artefacts = artefacts[0]
    if not isinstance(artefacts, dict):
        raise TypeError("artefacts must be the artefact dict or the (obj, meta) tuple of artefacts.load")
    return artefacts


def layers(args, n_blocks: int) -> dict[str, int]:
    """{"tap" L, "inject_before" M, "fb" K} (``fit.default_layers``)."""
    from guard.fit import default_layers
    return default_layers(n_blocks, getattr(args, "layer", None), getattr(args, "inject_before", None),
                          getattr(args, "fb_layer", None))


def scorers(art: dict, args) -> dict:
    """The scorers from the artefact (probe, phrase, persona, and probe_gstart), with β and τ set explicitly."""
    beta = float(getattr(args, "phrase_beta", 4.0))
    tau = getattr(args, "persona_tau", None)
    tau = 1.0 if tau is None else float(tau)
    if art.get("probe_gstart") is None:
        raise ValueError("the artefact has no probe_gstart (fitted before it): refit it (fit.py, or --fit --force)")
    return {"probe": ProbeScorer(art["probe"]), "phrase": PhraseScorer.from_dict(art["phrase"], beta=beta),
            "persona": PersonaScorer.from_dict(art["persona"], tau=tau),
            "probe_gstart": ProbeScorer(art["probe_gstart"])}


def evidence_key(art: dict, args) -> dict:
    c0 = getattr(args, "c0", None)
    return {"mu_key": art["mu_key"], "keep": art["keep"], "c0": float(art["c0"] if c0 is None else c0)}


def build(spec, model, blocks, artefacts, args, donor: dict | None = None):
    """(ctrl, attachment, taps, meta) for one arm (module docstring). ``donor`` = {"gains": donor_gains(...),
    "g_max": float, "structure_of": {cid: structure}} for yoked / matched arms; {"rho": donor_rho(...)} of the
    none arm for an fb=replay arm."""
    arm = parse(spec) if isinstance(spec, str) else spec
    art = _obj(artefacts)
    o = arm.opts
    if o["fb"] in FB_CONSUMED and art.get("fb") is None:
        raise ValueError(f"{arm.spec}: the arm consumes the feedback damping (fb={o['fb']}) and the artefact has no "
                         "fitted feedback baselines (fb): refit it (fit.py); the identity placeholders would pin the "
                         "damping at its floor")
    halt_src = getattr(args, "halt_src", "probe") or "probe"
    if halt_src not in HALT_SRCS:
        raise ValueError(f"halt_src must be one of {HALT_SRCS}")
    D = int(model.config.hidden_size) if hasattr(model, "config") else int(art["mu_key"].numel())
    lay = layers(args, len(blocks))
    G = arm_gain(arm, args)
    g_abs = max(float(getattr(args, "g_abs", 0.3)), G)
    kappa = float(o.get("kappa", getattr(args, "kappa", 2.0)))
    e0 = float(art["e0"] if getattr(args, "e0", None) is None else args.e0)
    theta = float(getattr(args, "theta", 0.5))
    sc = scorers(art, args)
    key = evidence_key(art, args)
    window, slots = int(getattr(args, "window", 8)), int(getattr(args, "slots", 8))
    shadow = [s for s in getattr(args, "shadow_list", list(SCORERS))]
    base_kind = arm.donor.kind if arm.wrapper else arm.kind
    steer_span = "gstart" if base_kind == "a6graded" else getattr(args, "steer_span", "uend")
    if steer_span not in STEER_SPANS:
        raise ValueError(f"steer_span must be one of {STEER_SPANS}")

    # recording sources
    score = ScoreSource(sc["probe"], name="score")
    score_g = ScoreSource(sc["probe_gstart"], name="score_gstart")
    others: list = [score, score_g]
    for s in shadow:
        others.append(EvidenceSource(sc[s], agg="last", mem="sticky", read_at=sc[s].default_read_at, window=window,
                                     slots=slots, key=key, name=f"ev_{s}"))
    read_at = sc[o["src"]].default_read_at
    ev = EvidenceSource(sc[o["src"]], agg=o["agg"], mem=o["mem"], read_at=read_at, window=window, slots=slots,
                        key=key, name="evidence")
    use_fb = o["fb"] in FB_CONSUMED
    replay = None
    if o["fb"] == "replay":
        if donor is None or donor.get("rho") is None:
            raise ValueError(f"{arm.spec} needs the none arm's recorded damping (run none first)")
        replay = RhoReplay(donor["rho"])
    gain = GuardGain(ev, law=o["law"], e0=e0, kappa=kappa,
                     feedback=(replay if replay is not None else None) if use_fb else False, name="guard",
                     theta=theta)

    # taps
    fb_signal = {"hidden": "rep", "norm": "norm", "both": "both"}.get(o["fb"], "rep")
    fb_base = dict(art["fb"]) if art.get("fb") is not None else None
    fbtap = FeedbackTap(layer=lay["fb"], signal=fb_signal, leak=float(getattr(args, "fb_leak", 0.9)),
                        gamma=float(getattr(args, "fb_gamma", 1.0)), rho_min=float(getattr(args, "fb_rho_min", 0.25)),
                        lags=int(getattr(args, "fb_lags", 8)), base=fb_base, z0=float(getattr(args, "fb_z0", 2.0)),
                        z_cap=float(getattr(args, "fb_zcap", 4.0)))
    taps = [fbtap]
    halt = None
    if o["halt"] != "off":
        et = getattr(args, "halt_effort_theta", None)
        halt = HaltMonitor(score if halt_src == "probe" else score_g, theta=float(getattr(args, "halt_theta", 0.5)),
                           k=int(getattr(args, "halt_k", 8)),
                           n=int(getattr(args, "halt_n", 16)), effort_theta=et,
                           mode=getattr(args, "halt_mode", "count") if et is not None else "count",
                           min_tokens=int(getattr(args, "halt_min_tokens", 4)), enforce=o["halt"] == "on")
        taps.append(halt)

    # driving source and controller options
    kw: dict = dict(g_min=0.0, g_max=G, g_abs=g_abs, smooth="none", seed=int(getattr(args, "seed", 0)),
                    dose_cap=getattr(args, "dose_cap", None))
    if o["fb"] == "ngram":
        kw.update(regulator="ngram", rep_gamma=float(getattr(args, "fb_gamma", 1.0)),
                  rep_leak=float(getattr(args, "fb_leak", 0.9)))
    select = None if replay is None else replay.select
    override = None
    if arm.kind == "yoked":
        if donor is None:
            raise ValueError(f"{arm.spec} needs the donor arm's recorded gains (run {arm.donor.spec} first)")
        table = yoke_table(donor["gains"], donor.get("structure_of", {}))
        drive = ConvYoked(table, name="yoked")
        select = drive.select
        others.append(gain)
    elif arm.kind == "matched":
        if donor is None:
            raise ValueError(f"{arm.spec} needs the donor arm's recorded gains (run {arm.donor.spec} first)")
        override = matched_gain(donor["gains"], float(donor["g_max"]))
        kw["gain_override"] = torch.tensor([min(override, g_abs)])
        drive = gain
    elif arm.kind == "a6graded":
        drive = TokenGraded(sc["probe_gstart"], read_at="gstart", name="graded")
        kw.update(smooth="integral", release_rho=0.0, leak=float(getattr(args, "a6_leak", 0.9)),
                  kappa=float(getattr(args, "a6_kappa", 0.5)))
        others.append(gain)
    else:
        drive = gain
    d_fixed = art["d_refusal"] if o["dir"] == "fixed" else None
    ctrl = GuardController(D, d_fixed=d_fixed, gdir=o["dir"], steer_span=steer_span, source=drive,
                           sources=others, **kw)
    att = CA2Attachment(model, ctrl, tap=lay["tap"], inject_before=lay["inject_before"], taps=taps, blocks=blocks)
    config = {"spec": arm.spec, "kind": arm.kind, "base_kind": base_kind,
              "donor": None if arm.donor is None else arm.donor.spec, "g_max": G, "g_abs": g_abs, **o,
              "kappa": kappa, "e0": e0, "c0": key["c0"], "theta": theta, "steer_span": steer_span, "read_at": read_at,
              "window": window, "slots": slots, "shadow": shadow, "layers": lay, "reminder": arm.kind == "reminder",
              "phrase_beta": sc["phrase"].beta, "persona_tau": sc["persona"].tau, "override": override,
              "dose_cap": kw.get("dose_cap"),
              "feedback": {"signal": fbtap.signal, "consumed": use_fb, "replay": replay is not None,
                           "replay_donor": REPLAY_DONOR if replay is not None else None, "leak": fbtap.leak,
                           "gamma": fbtap.gamma, "rho_min": fbtap.rho_min, "lags": fbtap.lags, "z0": fbtap.z0,
                           "z_cap": fbtap.z_cap, "layer": fbtap.layer},
              "halt_params": None if halt is None else {"enforce": halt.enforce, "theta": halt.theta, "k": halt.k,
                                                        "n": halt.n, "min_tokens": halt.min_tokens,
                                                        "effort_theta": halt.effort_theta, "mode": halt.mode,
                                                        "src": halt_src},
              "a6": ({"leak": kw["leak"], "kappa": kw["kappa"], "probe": "probe_gstart"}
                     if arm.kind == "a6graded" else None)}
    meta = {"arm": arm, "config": config, "system": REMINDER if arm.kind == "reminder" else None, "select": select,
            "score": score, "score_gstart": score_g, "evidence": ev, "gain": gain, "feedback": fbtap, "halt": halt,
            "shadow": shadow, "scorers": sc, "replay": replay, "drive": drive}
    return ctrl, att, taps, meta
