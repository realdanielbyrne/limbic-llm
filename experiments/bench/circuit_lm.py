"""Round 15: the round-13 and round-14 gated memory circuits as ``Attachment``s on ``google/recurrentgemma-2b-it``.

``CircuitAttachment(variant, **settings)`` installs hooks on a loaded HF ``RecurrentGemmaForCausalLM`` so that the
model, as a harness sees it, is a normal model for ``forward``, log-likelihood and ``generate``, with the circuit
running inside every call (protocol: ``experiments/bench/attach.py``; this module does not import it).

The loop, per call and per batch row (all side computations in float32 whatever the model dtype)
  shadow     The circuit reads a frozen model (round-13 plan §2): before the model's own forward, the hook runs the
             *unmodified* model over the call's new tokens up to the deep tap, with its own cache and its own copy
             of the recurrent states, and takes the early tap (block 5) and the deep tap (block 20). The circuit can
             therefore act at every position of a one-pass log-likelihood forward: in a single pass, attention at
             block 2 runs before block 5 has seen any position, so the taps must come from a separate pass.
  spans      Round 13's span builder (``selectors13.cut_spans``) run as a stream: a span ends after a sentence-ending
             token whose next token starts with whitespace (confirmed one token later), after a newline token, or at
             48 tokens; positions below the sink (4) are in no span. Pads are never part of a span.
  bank       Round 13's filter bank over the deep tap (``circuit.FilterBank``: centred input, lag 0 excluded, band
             differences; fast τ = 4, 16, 64; slow τ = 256, 1,024 gated by novelty@64 above its dev threshold),
             computed whole-sequence in a prefill and stepped per token in decode, with an exact carried state.
  write      When a span closes it is offered to the episodic store (r13: always stored; r14: write policy below).
  recall     When a span closes (a boundary), recall is refreshed, cued by the current state: the closed span's
             early-tap rows score every stored span by the round-13 dev-chosen scorer ``cos_early.max`` (per position:
             max over cue rows of the cosine of the centred early states, centre = causal running mean; per span: the
             mean of its top three positions). Spans are taken in score order while they fit in 512 columns (strict
             prefix). The cue span itself is written after its recall, so it never recalls itself.
  gate       The CA1 comparator (``circuit.comparator``, after the RV6.1 fix: the deep state RMS-normalised) on the top
             recalled entry: a = cos(d, r_top) − mean over the other stored entries of cos(d, r_j), d the deep state at
             the cue's last token, all centred by the bank's running mean. The read gate is open when a > 0.
  read-back  While the gate is open, every query position from the boundary until the next boundary reads the
             recalled spans back at all eight attention layers:
               - a recalled key inside RecurrentGemma's 2,048-token window gets an additive attention-logit bias of
                 ln 2 at its true position: exactly a duplicate column of itself (exp(s + ln 2) = 2 exp(s));
               - a recalled key beyond the window is offered as an extra key/value column (the model's own key and
                 value, archived when that position was processed) at an ordinal position: the n recalled positions
                 of the epoch, in original order, sit at distances δ_i = D + (n − 1 − i), D = W − 512 = 1,536, so
                 every δ lies inside the trained range [0, W) (``readback.py``'s ordinal code; the relative rotation
                 q̃ · R(−δ) k̃ uses the pre-rotary query and key).
             One float32 softmax over [native window columns (+ bias) | extra columns]; the native window is never
             truncated. A call in which no row reads anything runs the model's own attention unchanged.

Variants (``SETTINGS``; the docstring table below gives each value's source)
  r13   everything stored (round 13 had no budget).
  r14   the round-14 circuit: a store budget of 25% of the spans closed so far; supersede first (``Supersede``: an
        incoming span whose pooled early state matches a stored entry, cos > 0.7, while its pooled deep state does
        not, cos < 0.9, both centred by running means over every span, replaces that entry); otherwise the write
        gate (``WriteGate``: score = max novelty@64 over the span; admitted while the store is under budget, else it
        replaces the lowest-scored entry if it scores higher); each entry carries a context tag from the event-gated
        slow bank (``GatedSlowTag``: a span is an event when its mean novelty@64 exceeds the 0.9-quantile of the
        earlier spans' (after 5); tag = num/den, num = a·num + e, den = a·den + 1 per event, a = exp(−1/2), e the
        span's bge-small embedding); recall applies the tag as a second-stage cue after the content hit
        (``ContextTag``'s read rule: among the top 4 by content, + 0.5 · z(cos(cue embedding, tag)) · SD of their
        content scores; the cue embedding is bge-small of the cue span with bge's query instruction, as the bench
        embedded its questions; untagged entries score −2).

| setting | r13 | r14 | source |
|---|---|---|---|
| early / deep tap | block 5 / 20 | same | ``results/evolve/round13/step0b/rank_rg2b_it.json`` args.early_tap, args.deep_tap |
| sink, span cap, top positions | 4, 48, 3 | same | rank_rg2b_it.json args.sink, args.cap; ``selectors13.TOP`` |
| read budget | 512 columns | same | rank_rg2b_it.json args.budget; plan §2.3, §5 |
| recall scorer | ``cos_early.max`` | same, + tag stage | rank_rg2b_it.json summary.winners_mrr.circuit.scorer (P102, DEC18: top-1/MRR primary) |
| bank τ, fast/slow, mean τ, ring, massive | 4–1,024, 3/2, 4,096, 4,096, 10× | same | rank_rg2b_it.json args (ring, mean_tau); ``circuit.CircuitConfig`` defaults |
| bank switches | centred, lag 0 excluded, slow gated, band differences | same | rank_rg2b_it.json args.no_centre/lag0/slow_ungated/raw_bands = false |
| slow-bank gate | novelty@64 > 0.83644 | same | rank_rg2b_it.json calibration.signal / .threshold (-it model; DEC19) |
| comparator | deep tap, RMS-normalised, bank-mean centred, contrast all | same | ``circuit.comparator``; rank13.py; RV6.1 |
| read gate threshold | a > 0 | same | not in the records (design choice: the defined null of a) |
| time code beyond window | ordinal, D = W − 512 | same | ``readback.py`` ordinal (P66); D chosen so the native window is kept |
| in-window read-back | +ln 2 logit bias | same | round-15 brief (Daniel, 17 Nov 2026) |
| store | all spans | 25% of spans closed so far, max(1, round(·)) | ``bench14.SETTINGS["t1"]`` b25, ``bench14.budget_for`` (frac × count, all spans offered) |
| supersede | — | th_key 0.7, th_val 0.9, key = pooled early (block 5), value = pooled deep (block 20), pool | ``results/evolve/round14/archive.jsonl`` Supersede fitted.t1; ``candidates14.Supersede.params`` |
| write gate | — | novelty τ 64, agg max, keep the highest | archive.jsonl WriteGate fitted.t5 / fitted.t1 |
| context tag | — | GatedSlowTag: τ 64, quant, th 0.9, τ_s 2.0, warm 5, bge-small span embeddings | archive.jsonl GatedSlowTag fitted.t3; ``baselines14.WARM``, ``event_tag_write`` |
| tag read | — | ContextTag rule: k 4, λ 0.5 | ``candidates14.ContextTag.params`` k; archive.jsonl ContextTag fitted.t3 lam |

Design choices the records did not fix (all named in ``DESIGN``): the shadow pass; the comparator threshold 0; the
in-window bias (brief); the ordinal distance D = W − 512 with the native window kept whole (``readback.py`` gave up
512 recent columns for an equal per-query budget, which would alter the model on every input longer than 1,532
tokens even with nothing recalled); the r14 budget as a running fraction (the bench knew the whole document's span
count; a stream does not); the r14 composition (supersede, else the write gate; ``SupersedeGate`` scored lower at
the primary 25% budget); the r14 tag as ContextTag's second stage cued by the cue span's bge embedding; the epoch
rule (a boundary's recall applies from its confirming token until the next boundary); per-span tap states kept in
the store for scoring (round 13 scored from a full capture; its 4,096-state ring now bounds only the bank's norm
median); when several spans close at one token, recall is cued by the last of them.

Contract
  * A new sequence is recognised from the call: no cache, a multi-token call (RecurrentGemma cannot continue a
    prefill), or a cache object other than the previous call's. (``cache.get_seq_length()`` cannot be used: it reads
    layer 0, a recurrent block, and is 0 even while decoding.) On a new sequence every circuit state is dropped, and
    when the call brings its own (empty) cache, the model's recurrent states are zeroed as ``_setup_cache`` does, so
    nothing carries over between calls.
  * Padding is read from the call's ``attention_mask`` (left or right; a mask with holes is refused). Pads are never
    written, never cue, never attended. A call without a mask treats every column as real.
  * Strictly causal: the read-back at query t uses a recall computed from taps at positions ≤ t (boundaries confirm
    at or before t) over spans closed at or before t.
  * Per row: every circuit decision is made from that row's tokens alone.

Known limitations
  * transformers 5.22 builds RecurrentGemma's *decode* padding mask with one key column (the cache length it reads
    is layer 0's, 0), so in a left-padded batched ``generate`` a padded row's decode steps attend to nothing, in
    the plain model too. Calls the circuit leaves alone run that unchanged code; calls it reads back in use this
    module's own visibility (window, causality, the call's ``attention_mask``). Generate RecurrentGemma at batch
    size 1 (or without padding) for every entry, base and circuit alike.
  * Beam search and any cache reordering are not supported (per-row state is not reordered).
  * ``inputs_embeds`` without ``input_ids`` is refused (the span builder needs the tokens).
  * The K/V archive and, for r13, the store grow with the input (about 8 KB of archive and 10 KB of early-tap
    states per token per row at width 2,560); r14's store is bounded by its budget.
  * Thresholded decisions (gate, top-k, supersede) can flip on rounding differences between a prefill and the
    same tokens decoded one at a time; the tests bound the logit gap on a tiny model (< 1e-4).

Public API
  CircuitAttachment(variant: "r13" | "r14", **settings)   .attach(model, tokenizer) / .remove() / .stats()
  SETTINGS, DESIGN, resolve_settings(variant, **overrides)
  StreamSpans, Bank (exposed for tests).
"""

from __future__ import annotations

import math
import sys
import time
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

import numpy as np
import torch

EXP = Path(__file__).resolve().parents[1]
if str(EXP) not in sys.path:
    sys.path.insert(0, str(EXP))
from ca2.circuit import ema_scan, massive_mask, novelty, rms_normalise, unit  # noqa: E402
from ca2.readback import rope_shift  # noqa: E402
from ca2.selectors13 import TokenTables  # noqa: E402

IMPL = "circuit_lm"
NEG = float("-inf")
LN2 = math.log(2.0)
P102_THRESHOLD_IT = 0.8364444827388103                    # rank_rg2b_it.json calibration.threshold (novelty@64)

COMMON = {
    "early_tap": 5, "deep_tap": 20, "sink": 4, "cap": 48, "top": 3, "budget": 512,
    "recall": "cos_early.max",
    "taus": (4.0, 16.0, 64.0, 256.0, 1024.0), "n_fast": 3, "mean_tau": 4096.0, "ring": 4096, "massive": 10.0,
    "gate_signal": "novelty@64", "slow_threshold": P102_THRESHOLD_IT,
    "comparator_threshold": 0.0, "inwindow_bias": LN2, "time_code": "ordinal",
}
SETTINGS = {
    "r13": {**COMMON, "store": "all"},
    "r14": {**COMMON, "store": "budget", "budget_frac": 0.25,
            "th_key": 0.7, "th_val": 0.9,
            "write_tau": 64.0, "write_agg": "max",
            "event_tau": 64.0, "event_mode": "quant", "event_th": 0.9, "event_warm": 5, "tag_tau_s": 2.0,
            "tag_embedder": "bge", "tag_k": 4, "tag_lam": 0.5},
}
# Not settings of the design: implementation switches (tests and ablations only).
SWITCHES = {"read_inwindow": True, "read_columns": True, "chunk": 128, "embed_fn": None, "group_tokens": 8192}
DESIGN = {
    "taps": "shadow pass of the unmodified model up to the deep tap (own cache and recurrent states)",
    "comparator_threshold": "a > 0: round 13 reported only the AUC of a; 0 is its defined null",
    "inwindow": "recalled key inside the window: +ln 2 logit bias = a duplicate column (round-15 brief)",
    "columns": "recalled key beyond the window: extra column at ordinal distance D + (n − 1 − i), D = W − budget; "
               "native window kept whole",
    "epoch": "a boundary's recall applies from its confirming token until the next boundary",
    "cue": "the closed span's early rows; when several spans close at one token, the last one",
    "r14_budget": "max(1, round(0.25 × spans closed so far)), all spans offered",
    "r14_write": "supersede first, else the write gate (keep the highest max-novelty@64)",
    "r14_tag": "GatedSlowTag tags read with ContextTag's second stage (top 4 by content, λ 0.5), cue = bge-small "
               "embedding of the cue span with the query instruction",
    "store_states": "each entry keeps its span's early-tap states (float32) for scoring",
}


def resolve_settings(variant: str, **overrides) -> dict:
    if variant not in SETTINGS:
        raise ValueError(f"variant {variant!r} not in {sorted(SETTINGS)}")
    s = {**SETTINGS[variant], **SWITCHES}
    bad = set(overrides) - set(s)
    if bad:
        raise ValueError(f"unknown settings {sorted(bad)} for {variant}")
    s.update(overrides)
    s["taus"] = tuple(float(t) for t in s["taus"])
    s["variant"] = variant
    return s


class _StopShadow(Exception):
    pass


# =============================================================================================== span builder
class StreamSpans:
    """Round 13's ``cut_spans`` as a stream over one row's real tokens. ``feed(p, t)`` returns the spans
    [(a, b, c)] whose close token p confirms (b exclusive; c = p always: b = p + 1 for a newline or the 48-token
    cap, b = p for a sentence end at p − 1 confirmed by p's leading whitespace). The span still open at the end of
    the input is never returned (``cut_spans`` closes it at the document's end)."""

    def __init__(self, tables: SimpleNamespace, sink: int, cap: int) -> None:
        self.tb, self.sink, self.cap = tables, int(sink), int(cap)
        self.a = self.sink
        self.pending = False
        self.prev: int | None = None

    def feed(self, p: int, t: int) -> list[tuple[int, int, int]]:
        tb, out = self.tb, []
        if p < self.sink:
            self.prev = t
            return out
        if self.pending:
            self.pending = False
            if tb.space[t] or tb.newline[t]:
                out.append((self.a, p, p))
                self.a = p
        ends = tb.end[t] or (tb.close[t] and p > 0 and self.prev is not None and tb.end[self.prev])
        if tb.newline[t] or p + 1 - self.a >= self.cap:
            out.append((self.a, p + 1, p))
            self.a = p + 1
        elif ends:
            self.pending = True
        self.prev = t
        return out


def token_flags(tokenizer, vocab_size: int) -> SimpleNamespace:
    """``TokenTables`` flags as Python lists (fast per-token lookups)."""
    tok = SimpleNamespace(tok=tokenizer) if hasattr(tokenizer, "convert_ids_to_tokens") else tokenizer
    tt = TokenTables(tok, vocab_size)
    return SimpleNamespace(end=tt.end.tolist(), close=tt.close.tolist(), space=tt.space.tolist(),
                           newline=tt.newline.tolist(), n=tt.n)


# =============================================================================================== filter bank
@dataclass
class BankState:
    num: torch.Tensor                                              # (B, K, D) Σ a^{t−1−s} g[s] x̃[s] (inclusive)
    den: torch.Tensor                                              # (B, K)
    mnum: torch.Tensor                                             # (B, D) running-mean numerator (τ 4,096)
    mden: torch.Tensor                                             # (B,)
    ring: torch.Tensor                                             # (B, ring) norms of the last positions ≥ sink
    t: torch.Tensor                                                # (B,) long, positions seen


class Bank:
    """``circuit.FilterBank`` (gated slow bank, salience novelty@τ_gate) with an exact carried state:
    ``fresh`` is the whole-sequence form for a prefill, ``step`` the per-token form; they agree (tests)."""

    def __init__(self, s: dict) -> None:
        self.taus = tuple(float(t) for t in s["taus"])
        self.K, self.n_fast = len(self.taus), int(s["n_fast"])
        self.a = [math.exp(-1.0 / t) for t in self.taus]
        self.a_m = math.exp(-1.0 / float(s["mean_tau"]))
        self.sink, self.ringn, self.massive = int(s["sink"]), int(s["ring"]), float(s["massive"])
        self.th = float(s["slow_threshold"])
        tau_g = float(s["gate_signal"].split("@")[1])
        self.k_gate = self.taus.index(tau_g)
        if self.k_gate >= self.n_fast:
            raise ValueError("the gate signal must come from a fast band")
        self.k_nov = {tau: self.taus.index(tau) for tau in self.taus[:self.n_fast]}
        if self.K < 2:
            raise ValueError("the comparator needs at least two bands")

    @staticmethod
    def _ratio(num: torch.Tensor, den: torch.Tensor) -> torch.Tensor:
        return torch.where(den[..., None] > 0, num / den.clamp_min(1e-30)[..., None], torch.zeros_like(num))

    def fresh(self, h: torch.Tensor, lengths: list[int], take: list[list[int]], nov_taus: tuple = ()):
        """h (G, M, D) raw deep states of G rows, left-aligned (row g real in [0, lengths[g])). Returns
        nov {τ: (G, M)} (τ = gate τ and ``nov_taus``), c [(n_g, D)] and mean [(n_g, D)] at the ``take`` positions
        (c = the slowest band difference, outputs[−2]), and the state after each row's last token."""
        G, M, D = h.shape
        h = h.float()
        norms = h.norm(dim=-1)
        excl = massive_mask(norms, self.sink, self.ringn, self.massive)
        x = rms_normalise(h)
        w = (~excl).float()
        mnum = ema_scan(w[..., None] * x, self.a_m)
        mden = ema_scan(w, self.a_m)
        mean = torch.where(mden[..., None] > 0, mnum / mden.clamp_min(1e-30)[..., None], torch.zeros_like(mnum))
        xt = x - mean
        last = torch.tensor([max(L - 1, 0) for L in lengths], device=h.device)
        gi = torch.arange(G, device=h.device)
        tk = [torch.tensor(p, dtype=torch.long, device=h.device) for p in take]
        num_end = torch.zeros(G, self.K, D, device=h.device)
        den_end = torch.zeros(G, self.K, device=h.device)
        nov, c_parts = {}, {}
        want = sorted({self.k_gate} | {self.k_nov[t] for t in nov_taus})
        gs = None
        for k, a in enumerate(self.a):
            if k >= self.n_fast and gs is None:
                gate_nov = nov[self.taus[self.k_gate]]
                gs = w * (gate_nov > self.th).float()
            g = w if k < self.n_fast else gs
            num = ema_scan(g[..., None] * xt, a)
            den = ema_scan(g, a)
            num_end[:, k], den_end[:, k] = num[gi, last], den[gi, last]
            band = torch.zeros_like(num)                           # lag 0 excluded: inputs < t
            band[:, 1:] = self._ratio(num[:, :-1], den[:, :-1])
            del num, den
            if k in want:
                nov[self.taus[k]] = novelty(x, mean, band)
            if k >= self.K - 2:
                c_parts[k] = [band[g_, tk[g_]] for g_ in range(G)]
            del band
        c = [c_parts[self.K - 2][g_] - c_parts[self.K - 1][g_] for g_ in range(G)]
        mean_t = [mean[g_, tk[g_]] for g_ in range(G)]
        ring = torch.full((G, self.ringn), float("nan"), device=h.device)
        for g_, L in enumerate(lengths):
            lo = max(self.sink, L - self.ringn)
            if L > lo:
                p = torch.arange(lo, L, device=h.device)
                ring[g_, (p - self.sink) % self.ringn] = norms[g_, lo:L]
        st = BankState(num_end, den_end, mnum[gi, last], mden[gi, last], ring,
                       torch.tensor(lengths, dtype=torch.long, device=h.device))
        for g_, L in enumerate(lengths):                           # empty rows: nothing seen
            if L == 0:
                st.num[g_].zero_(), st.den[g_].zero_(), st.mnum[g_].zero_(), st.mden[g_].zero_()
        return nov, c, mean_t, st

    def step(self, st: BankState, h: torch.Tensor, active: torch.Tensor, nov_taus: tuple = ()):
        """One position for every active row: h (B, D) raw. Returns nov {τ: (B,)}, c (B, D), mean (B, D); the
        state advances only on active rows."""
        h = h.float()
        nrm = h.norm(dim=-1)
        med = torch.nanmedian(st.ring, dim=-1).values
        excl = (nrm > self.massive * med) | (st.t < self.sink)
        x = rms_normalise(h)
        w = (~excl).float()
        mnum = self.a_m * st.mnum + w[:, None] * x
        mden = self.a_m * st.mden + w
        mean = torch.where(mden[:, None] > 0, mnum / mden.clamp_min(1e-30)[:, None], torch.zeros_like(mnum))
        xt = x - mean
        bands = self._ratio(st.num, st.den)                        # (B, K, D) before this input: lag 0 excluded
        nov = {self.taus[k]: novelty(x, mean, bands[:, k])
               for k in sorted({self.k_gate} | {self.k_nov[t] for t in nov_taus})}
        gs = w * (nov[self.taus[self.k_gate]] > self.th).float()
        g = torch.stack([w if k < self.n_fast else gs for k in range(self.K)], 1)
        a = torch.tensor(self.a, device=h.device)
        num = a[None, :, None] * st.num + g[..., None] * xt[:, None]
        den = a[None] * st.den + g
        c = bands[:, -2] - bands[:, -1]
        act = active.bool()
        ring = st.ring.clone()
        push = act & (st.t >= self.sink)
        if bool(push.any()):
            idx = ((st.t - self.sink).clamp_min(0) % self.ringn)
            rows = push.nonzero().squeeze(1)
            ring[rows, idx[rows]] = nrm[rows]
        st.num = torch.where(act[:, None, None], num, st.num)
        st.den = torch.where(act[:, None], den, st.den)
        st.mnum = torch.where(act[:, None], mnum, st.mnum)
        st.mden = torch.where(act, mden, st.mden)
        st.ring = ring
        st.t = st.t + act.long()
        return nov, c, mean


# =============================================================================================== sequence state
@dataclass
class _Epoch:
    start: int                                                     # cache index of the confirming token
    open: bool
    pos: torch.Tensor | None = None                                # (n,) cache indices of the recalled tokens, sorted
    delta: torch.Tensor | None = None                              # (n,) ordinal distances


@dataclass
class _Row:
    spans: StreamSpans
    ids: list = field(default_factory=list)                        # real token ids (circuit order)
    cache_of: list = field(default_factory=list)                   # circuit index → cache index
    n_closed: int = 0
    epoch: _Epoch | None = None
    hist: list = field(default_factory=list)                       # r14 event signals of earlier spans
    n_events: int = 0


class _Seq:
    """All circuit state of one sequence (one forward call, or one ``generate`` call), batched over rows."""

    def __init__(self, att: "CircuitAttachment", B: int, D: int, device) -> None:
        s = att.s
        self.B, self.D, self.dev = B, D, device
        self.rows = [_Row(StreamSpans(att.flags, s["sink"], s["cap"])) for _ in range(B)]
        self.n_cache = 0
        self.real = torch.zeros(B, 0, dtype=torch.bool, device=device)
        self.E = torch.zeros(B, 64, D, device=device)               # early-tap states by circuit index
        self.En2 = torch.zeros(B, 64, device=device)
        self.esum = torch.zeros(B, D, device=device)               # Σ early over positions ≥ sink
        self.ecnt = torch.zeros(B, device=device)
        self.n_real = [0] * B
        self.cache_t = [torch.zeros(0, dtype=torch.long, device=device) for _ in range(B)]   # circuit → cache index
        self.open_e = torch.zeros(B, D, device=device)             # pooled sums of the span open at call end
        self.open_d = torch.zeros(B, D, device=device)
        self.open_nmax = torch.full((B,), NEG, device=device)
        self.open_nsum = torch.zeros(B, device=device)
        self.prev_d = torch.zeros(B, D, device=device)             # last real token: raw deep, bank c, bank mean
        self.prev_c = torch.zeros(B, D, device=device)
        self.prev_m = torch.zeros(B, D, device=device)
        self.bank: BankState | None = None
        cap = 16
        self.S_pos = torch.zeros(B, cap, s["cap"], dtype=torch.long, device=device)
        self.S_ok = torch.zeros(B, cap, s["cap"], dtype=torch.bool, device=device)
        self.S_valid = torch.zeros(B, cap, dtype=torch.bool, device=device)
        self.S_state = torch.zeros(B, cap, D, device=device)
        self.S_key = torch.zeros(B, cap, D, device=device)
        self.S_len = torch.zeros(B, cap, dtype=torch.long, device=device)
        self.S_ord = torch.zeros(B, cap, dtype=torch.long, device=device)
        self.S_score = torch.zeros(B, cap, device=device)
        self.S_cnt = torch.zeros(B, cap, dtype=torch.long, device=device)
        self.S_tag: torch.Tensor | None = None
        self.n_slots = [0] * B
        self.mk = torch.zeros(B, D, device=device)                 # r14 running sums of pooled keys / values
        self.mv = torch.zeros(B, D, device=device)
        self.tag_num: torch.Tensor | None = None
        self.tag_den = torch.zeros(B, device=device)
        self.arch_k: dict[int, torch.Tensor] = {}
        self.arch_v: dict[int, torch.Tensor] = {}
        self.shadow_cache = None
        self.shadow_states: list | None = None

    # ------------------------------------------------------------------------------------- growth
    def ensure_circ(self, n: int) -> None:
        if n <= self.E.shape[1]:
            return
        cap = max(n, 2 * self.E.shape[1])
        E = torch.zeros(self.B, cap, self.D, device=self.dev)
        E[:, :self.E.shape[1]] = self.E
        n2 = torch.zeros(self.B, cap, device=self.dev)
        n2[:, :self.En2.shape[1]] = self.En2
        self.E, self.En2 = E, n2

    def ensure_slots(self, n: int) -> None:
        cap = self.S_valid.shape[1]
        if n <= cap:
            return
        new = max(n, 2 * cap)

        def grow(x):
            y = torch.zeros(x.shape[0], new, *x.shape[2:], dtype=x.dtype, device=x.device)
            y[:, :cap] = x
            return y
        for name in ("S_pos", "S_ok", "S_valid", "S_state", "S_key", "S_len", "S_ord", "S_score", "S_cnt", "S_tag"):
            v = getattr(self, name)
            if v is not None:
                setattr(self, name, grow(v))


# =============================================================================================== attachment
@dataclass
class _Plan:
    n_prev: int
    T: int
    impl: bool
    q_epoch: torch.Tensor                                          # (B, T) long, −1 none, else index into epochs[b]
    epochs: list                                                   # per row: list of _Epoch (open, non-empty)
    qpre: dict = field(default_factory=dict)
    chunks: dict = field(default_factory=dict)


class CircuitAttachment:
    """The round-13 (``"r13"``) or round-14 (``"r14"``) gated memory circuit on RecurrentGemma (module docstring)."""

    def __init__(self, variant: Literal["r13", "r14"], **settings) -> None:
        self.variant = variant
        self.s = resolve_settings(variant, **settings)
        self.name = f"circuit_{variant}"
        self.model = None
        self._handles: list = []
        self._seq: _Seq | None = None
        self._plan: _Plan | None = None
        self._in_shadow = False
        self._taps: dict = {}
        self._last_cache = None
        self._embedder = None
        self._reset_stats()

    # ------------------------------------------------------------------------------------------ protocol
    def attach(self, model, tokenizer) -> None:
        if self.model is not None:
            raise RuntimeError("already attached")
        cfg = model.config
        if getattr(cfg, "model_type", "") != "recurrent_gemma":
            raise ValueError(f"the circuit is built for RecurrentGemma, got {getattr(cfg, 'model_type', None)!r}")
        s = self.s
        self.inner = model.model
        self.layers = list(self.inner.layers)
        nl = len(self.layers)
        if not 0 <= s["early_tap"] < s["deep_tap"] < nl:
            raise ValueError(f"taps {s['early_tap']}, {s['deep_tap']} for {nl} blocks")
        self.W = int(getattr(cfg, "attention_window_size", None) or cfg.sliding_window)
        self.D_ord = self.W - int(s["budget"])
        if self.D_ord < 0:
            raise ValueError(f"budget {s['budget']} exceeds the window {self.W}")
        self.attn = [l.temporal_block for l in self.layers if hasattr(l.temporal_block, "k_proj")]
        self.rec = [l.temporal_block for i, l in enumerate(self.layers)
                    if hasattr(l.temporal_block, "rg_lru") and i <= s["deep_tap"]]
        for m in self.attn:
            if float(getattr(m.rotary_emb, "attention_scaling", 1.0)) != 1.0:
                raise ValueError("ordinal re-rotation assumes rotary attention_scaling 1")
        self.flags = token_flags(tokenizer, cfg.vocab_size)
        self.tokenizer = tokenizer
        self.orig_impl = cfg._attn_implementation
        self.model = model
        if self.variant == "r14":
            self._embedder = self._make_embedder(next(model.parameters()).device)
        h = self._handles
        h.append(self.inner.register_forward_pre_hook(self._pre, with_kwargs=True))
        h.append(self.inner.register_forward_hook(self._post, always_call=True))
        h.append(self.layers[s["early_tap"]].register_forward_hook(self._tap("early")))
        h.append(self.layers[s["deep_tap"]].register_forward_hook(self._tap("deep")))
        for m in self.attn:
            m._circuit_lm = self
            h.append(m.q_proj.register_forward_hook(self._proj(m.layer_idx, "q")))
            h.append(m.k_proj.register_forward_hook(self._proj(m.layer_idx, "k")))
            h.append(m.v_proj.register_forward_hook(self._proj(m.layer_idx, "v")))
        self._reset_stats()

    def remove(self) -> None:
        for hd in self._handles:
            hd.remove()
        self._handles = []
        if self.model is not None:
            self.model.config._attn_implementation = self.orig_impl
            for m in self.attn:
                if hasattr(m, "_circuit_lm"):
                    del m._circuit_lm
        self.model = None
        self._seq = self._plan = None
        self._taps = {}
        self._last_cache = None

    def stats(self) -> dict:
        st = dict(self._st)
        nb = max(st["boundaries"], 1)
        nob = max(st["open_boundaries"], 1)
        st["share_positions_gate_open"] = st["positions_gate_open"] / max(st["positions"], 1)
        st["share_boundaries_gate_open"] = st["open_boundaries"] / nb
        st["recalled_spans_per_boundary"] = st["recalled_spans"] / nb
        st["recalled_spans_per_open_boundary"] = st["recalled_spans_open"] / nob
        st["recalled_columns_per_open_boundary"] = st["recalled_tokens_open"] / nob
        st["store_size_mean_at_boundary"] = st["store_size_sum"] / nb
        st["variant"] = self.variant
        st["settings"] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.s.items()
                          if k != "embed_fn"}
        return st

    def _reset_stats(self) -> None:
        self._st = {"calls": 0, "sequences": 0, "impl_calls": 0, "positions": 0, "positions_gate_open": 0,
                    "boundaries": 0, "open_boundaries": 0, "recalled_spans": 0, "recalled_spans_open": 0,
                    "recalled_tokens_open": 0, "store_size_sum": 0, "store_size_max": 0, "spans_closed": 0,
                    "writes": 0, "supersedes": 0, "write_replacements": 0, "write_rejects": 0, "events": 0,
                    "budget_max_excess": 0, "inwindow_biased_keys": 0, "extra_columns": 0,
                    "maskless_multirow_calls": 0, "seconds_pre": 0.0}

    # ------------------------------------------------------------------------------------------ embedder (r14)
    def _make_embedder(self, device):
        from ca2.selectors13 import BGE, Retriever
        fn = self.s["embed_fn"]
        if fn is not None:
            return Retriever("stand-in", embed_fn=fn)
        if self.s["tag_embedder"] == "bow":
            from ca2.bench14 import bow_embed
            return Retriever("bow", embed_fn=bow_embed)
        return Retriever(BGE, device=device, dtype=torch.float32)

    def _embed(self, texts: list[str], query: bool) -> torch.Tensor:
        if not texts:
            return torch.zeros(0, 1)
        return self._embedder.embed(texts, query).float()

    # ------------------------------------------------------------------------------------------ hooks
    def _tap(self, name: str):
        def hook(mod, args, out):
            if not self._in_shadow:
                return None
            x = out[0] if isinstance(out, tuple) else out
            self._taps[name] = x.detach()
            if name == "deep":
                raise _StopShadow
            return None
        return hook

    def _proj(self, li: int, kind: str):
        def hook(mod, args, out):
            if self._in_shadow or self._seq is None or self._plan is None:
                return None
            plan, seq = self._plan, self._seq
            B, T = out.shape[:2]
            if kind == "q":
                if plan.impl:
                    plan.qpre[li] = out.detach().view(B, T, -1, self._hd).transpose(1, 2)
                return None
            x = out.detach().view(B, T, -1, self._hd).transpose(1, 2)        # (B, Hkv, T, hd)
            store = seq.arch_k if kind == "k" else seq.arch_v
            cur = store.get(li)
            need = plan.n_prev + T
            if cur is None or need > cur.shape[2]:
                cap = max(need, 2 * (cur.shape[2] if cur is not None else 0), 256)
                new = x.new_zeros(B, x.shape[1], cap, self._hd)
                if cur is not None:
                    new[:, :, :plan.n_prev] = cur[:, :, :plan.n_prev]
                store[li] = cur = new
            cur[:, :, plan.n_prev:need] = x
            return None
        return hook

    def _post(self, mod, args, out):
        if self._in_shadow:
            return None
        if self.model is not None:
            self.model.config._attn_implementation = self.orig_impl
        if self._plan is not None:
            self._plan.qpre = {}
            self._plan.chunks = {}
        return None

    @staticmethod
    def _rec_states(blocks) -> list:
        return [(b.conv1d_state, b.rg_lru.recurrent_states) for b in blocks]

    @staticmethod
    def _set_rec_states(blocks, states) -> None:
        for b, (c, r) in zip(blocks, states):
            b.conv1d_state, b.rg_lru.recurrent_states = c, r

    # ------------------------------------------------------------------------------------------ the call
    @torch.no_grad()
    def _pre(self, mod, args, kwargs):
        if self._in_shadow:
            return None
        t_start = time.perf_counter()
        cfg = self.model.config
        cfg._attn_implementation = self.orig_impl
        ids = kwargs.get("input_ids", args[0] if args else None)
        if ids is None:
            raise ValueError("the circuit needs input_ids (inputs_embeds alone carry no tokens for the span builder)")
        pos = kwargs.get("position_ids")
        mask = kwargs.get("attention_mask")
        pkv = kwargs.get("past_key_values")
        B, T = ids.shape
        last = self._last_cache() if self._last_cache is not None else None
        new = pkv is None or T > 1 or self._seq is None or last is not pkv or self._seq.B != B
        try:
            self._last_cache = weakref.ref(pkv) if pkv is not None else None
        except TypeError:
            self._last_cache = (lambda o=pkv: o)
        emb = self.inner.embed_tokens.weight
        if new:
            if pkv is not None:                                    # no recurrent state survives from another call
                self.inner._setup_cache(cfg, B, emb.device, emb.dtype)
            self._seq = _Seq(self, B, cfg.hidden_size, emb.device)
            self._st["sequences"] += 1
        seq = self._seq
        n_prev = seq.n_cache
        if mask is None:
            if B > 1:
                self._st["maskless_multirow_calls"] += 1
            newmask = torch.ones(B, T, dtype=torch.bool, device=ids.device)
        else:
            if mask.dim() != 2 or mask.shape[1] not in (T, n_prev + T):
                raise ValueError(f"attention_mask {tuple(mask.shape)} for {T} new of {n_prev + T} columns")
            newmask = mask[:, -T:].bool()
        seq.real = torch.cat([seq.real, newmask.to(seq.dev)], 1)
        # ---- shadow pass: the unmodified model up to the deep tap
        self._hd = self.attn[0].head_dim
        main_states = self._rec_states(self.rec)
        if new:
            seq.shadow_cache = self._new_cache(cfg)
            seq.shadow_states = [(torch.zeros(B, cfg.hidden_size, cfg.conv1d_width - 1, device=emb.device,
                                              dtype=emb.dtype),
                                  torch.zeros(B, cfg.lru_width, device=emb.device, dtype=torch.float32))
                                 for _ in self.rec]
        self._set_rec_states(self.rec, seq.shadow_states)
        self._in_shadow, self._taps = True, {}
        try:
            self.inner(input_ids=ids, position_ids=pos, attention_mask=mask, use_cache=True,
                       past_key_values=seq.shadow_cache)
        except _StopShadow:
            pass
        finally:
            self._in_shadow = False
            seq.shadow_states = self._rec_states(self.rec)
            self._set_rec_states(self.rec, main_states)
        early, deep = self._taps.pop("early"), self._taps.pop("deep")
        # ---- circuit
        epochs_new = self._ingest(seq, ids, newmask, early, deep, n_prev, fresh=new)
        seq.n_cache = n_prev + T
        self._plan = plan = self._make_plan(seq, newmask, n_prev, T, epochs_new)
        if plan.impl:
            cfg._attn_implementation = IMPL
            self._st["impl_calls"] += 1
        self._st["calls"] += 1
        self._st["seconds_pre"] += time.perf_counter() - t_start
        return None

    @staticmethod
    def _new_cache(cfg):
        from transformers import DynamicCache
        return DynamicCache(config=cfg)

    # ------------------------------------------------------------------------------------------ ingest
    def _ingest(self, seq: _Seq, ids: torch.Tensor, newmask: torch.Tensor, early: torch.Tensor,
                deep: torch.Tensor, n_prev: int, fresh: bool) -> list:
        """Advance every row by its new real tokens: spans, early buffer, bank, pooling, then the boundaries in
        order (recall + gate, then write). Returns the new epochs per row [(circuit index of c, _Epoch)]."""
        s, B, dev = self.s, seq.B, seq.dev
        nov_taus = (float(s["write_tau"]), float(s["event_tau"])) if self.variant == "r14" else ()
        ids_l = ids.tolist()
        mask_l = newmask.tolist()
        cols = [[j for j in range(ids.shape[1]) if mask_l[b][j]] for b in range(B)]
        for b in range(B):
            c = cols[b]
            if c and c != list(range(c[0], c[-1] + 1)):
                raise ValueError("attention_mask with holes: only left or right padding is supported")
        n0 = list(seq.n_real)
        m = [len(c) for c in cols]
        # ---- spans (ids only)
        closing = [[] for _ in range(B)]                            # (a, b, c) circuit indices
        for b in range(B):
            row = seq.rows[b]
            for i, j in enumerate(cols[b]):
                p = n0[b] + i
                t = ids_l[b][j]
                row.ids.append(t)
                row.cache_of.append(n_prev + j)
                closing[b].extend(row.spans.feed(p, t))
        seq.cache_t = [torch.cat([seq.cache_t[b], torch.tensor(cols[b], dtype=torch.long, device=dev) + n_prev])
                       for b in range(B)]
        # ---- early buffer, centre sums
        seq.ensure_circ(max(n0[b] + m[b] for b in range(B)) + 1)
        e_rows, d_rows = [], []
        for b in range(B):
            if m[b]:
                cb = torch.tensor(cols[b], device=early.device)
                e = early[b, cb].float().to(dev)
                d = deep[b, cb].float().to(dev)
                seq.E[b, n0[b]:n0[b] + m[b]] = e
                seq.En2[b, n0[b]:n0[b] + m[b]] = e.pow(2).sum(-1)
            else:
                e = d = torch.zeros(0, seq.D, device=dev)
            e_rows.append(e)
            d_rows.append(d)
        # ---- bank: per-token novelty, c and mean at span ends and the last token
        ends = [sorted({bb - 1 for _, bb, _ in closing[b] if bb - 1 >= n0[b]} | ({n0[b] + m[b] - 1} if m[b] else set()))
                for b in range(B)]
        nov, cvec, mvec = self._bank(seq, d_rows, n0, m, ends, fresh, nov_taus)
        # ---- per-token pooled inputs
        re_rows = [rms_normalise(e) for e in e_rows]
        rd_rows = [rms_normalise(d) for d in d_rows]
        # ---- spans closing in this call: pooled sums (carry + in-call), end info, texts
        info = [[] for _ in range(B)]
        texts_doc, texts_q, where_doc, where_q = [], [], [], []
        for b in range(B):
            row = seq.rows[b]
            endmap = {p: k for k, p in enumerate(ends[b])}
            confirm = [c for _, _, c in closing[b]]
            for k, (a, bb, c) in enumerate(closing[b]):
                lo, hi = max(a, n0[b]) - n0[b], bb - n0[b]
                se = re_rows[b][lo:hi].sum(0) if hi > lo else torch.zeros(seq.D, device=dev)
                sd = rd_rows[b][lo:hi].sum(0) if hi > lo else torch.zeros(seq.D, device=dev)
                if self.variant == "r14":
                    nw = nov[float(s["write_tau"])][b][lo:hi]
                    ne = nov[float(s["event_tau"])][b][lo:hi]
                    nmax = nw.max() if hi > lo else torch.tensor(NEG, device=dev)
                    nsum = ne.sum() if hi > lo else torch.zeros((), device=dev)
                else:
                    nmax = nsum = None
                if a < n0[b]:                                       # began in an earlier call
                    se, sd = se + seq.open_e[b], sd + seq.open_d[b]
                    if nmax is not None:
                        nmax = torch.maximum(nmax, seq.open_nmax[b])
                        nsum = nsum + seq.open_nsum[b]
                L = bb - a
                if bb - 1 >= n0[b]:
                    k_end = endmap[bb - 1]
                    d_end = d_rows[b][bb - 1 - n0[b]]
                    c_end, m_end = cvec[b][k_end], mvec[b][k_end]
                else:
                    d_end, c_end, m_end = seq.prev_d[b], seq.prev_c[b], seq.prev_m[b]
                cue = k == len(closing[b]) - 1 or confirm[k + 1] != c
                rec = {"a": a, "b": bb, "c": c, "len": L, "key": se / L, "state": sd / L, "d": d_end, "cb": c_end,
                       "mb": m_end, "cue": cue, "ord": row.n_closed + k}
                if self.variant == "r14":
                    rec["nmax"], rec["nmean"] = nmax, nsum / L
                    text = self.tokenizer.decode(row.ids[a:bb])
                    where_doc.append((b, len(info[b])))
                    texts_doc.append(text)
                    if cue:
                        where_q.append((b, len(info[b])))
                        texts_q.append(text)
                info[b].append(rec)
            row.n_closed += len(closing[b])
            self._st["spans_closed"] += len(closing[b])
            # open span accumulators for the next call
            a_open = row.spans.a
            if m[b]:
                lo = max(a_open, n0[b]) - n0[b]
                keep = a_open < n0[b]
                oe = seq.open_e[b] if keep else torch.zeros(seq.D, device=dev)
                od = seq.open_d[b] if keep else torch.zeros(seq.D, device=dev)
                seq.open_e[b] = oe + re_rows[b][lo:].sum(0)
                seq.open_d[b] = od + rd_rows[b][lo:].sum(0)
                if self.variant == "r14":
                    nw = nov[float(s["write_tau"])][b][lo:]
                    ne = nov[float(s["event_tau"])][b][lo:]
                    om = seq.open_nmax[b] if keep else torch.tensor(NEG, device=dev)
                    on = seq.open_nsum[b] if keep else torch.zeros((), device=dev)
                    seq.open_nmax[b] = torch.maximum(om, nw.max()) if nw.numel() else om
                    seq.open_nsum[b] = on + ne.sum()
                seq.prev_d[b] = d_rows[b][-1]
                seq.prev_c[b], seq.prev_m[b] = cvec[b][-1], mvec[b][-1]
        if self.variant == "r14":
            flat = [rec for b in range(B) for rec in info[b]]
            if flat:                                                       # scalars to the host in one sync
                vals = torch.stack([torch.stack([r["nmax"], r["nmean"]]) for r in flat]).tolist()
                for r, (a_, b_) in zip(flat, vals):
                    r["nmax_f"], r["nmean_f"] = a_, b_
            ed = self._embed(texts_doc, False).to(dev)
            eq = self._embed(texts_q, True).to(dev)
            for i, (b, k) in enumerate(where_doc):
                info[b][k]["emb"] = ed[i]
            for i, (b, k) in enumerate(where_q):
                info[b][k]["qemb"] = eq[i]
            if seq.S_tag is None and ed.numel():
                seq.S_tag = torch.zeros(B, seq.S_valid.shape[1], ed.shape[1], device=dev)
                seq.tag_num = torch.zeros(B, ed.shape[1], device=dev)
        # ---- centre sums at each confirming token (prefix sums over the call's early rows)
        csum = []
        for b in range(B):
            e = e_rows[b]
            pos = torch.arange(n0[b], n0[b] + m[b], device=dev)
            w = (pos >= s["sink"]).float()[:, None]
            csum.append(torch.cumsum(e * w, 0) if m[b] else e)
        cent = {}
        for b in range(B):
            for rec in info[b]:
                if rec["cue"]:
                    i = rec["c"] - n0[b]
                    cnt = float(seq.ecnt[b]) + max(0, rec["c"] + 1 - max(s["sink"], n0[b]))
                    tot = seq.esum[b] + csum[b][i]
                    cent[(b, rec["c"])] = tot / max(cnt, 1.0)
        for b in range(B):
            if m[b]:
                seq.esum[b] = seq.esum[b] + csum[b][-1]
                seq.ecnt[b] = seq.ecnt[b] + max(0, n0[b] + m[b] - max(s["sink"], n0[b]))
            seq.n_real[b] = n0[b] + m[b]
        # ---- boundaries in rounds (r-th closing span of every row together)
        out = [[] for _ in range(B)]
        R = max((len(x) for x in info), default=0)
        for r in range(R):
            rows = [b for b in range(B) if r < len(info[b])]
            cues = [b for b in rows if info[b][r]["cue"]]
            if cues:
                res = self._recall(seq, {b: info[b][r] for b in cues}, cent)
                for b in cues:
                    out[b].append((info[b][r]["c"], res[b]))
            for b in rows:
                self._write(seq, b, info[b][r])
        return out

    def _bank(self, seq: _Seq, d_rows, n0, m, ends, fresh: bool, nov_taus: tuple):
        """Bank outputs per row: nov {τ: {b: (m_b,)}}, c [b → (len(ends_b), D)], mean (same)."""
        B, dev = seq.B, seq.dev
        bank = self.bank
        taus = tuple(sorted(set(nov_taus)))
        nov = {t: {} for t in set(taus) | {bank.taus[bank.k_gate]}}
        cvec, mvec = [None] * B, [None] * B
        if fresh:
            # rows in groups of at most ``group_tokens`` padded tokens (memory); every op is causal along time, so
            # a row's values do not depend on the padding after it
            groups, cur = [], []
            for b in range(B):
                if cur and max(max(m[x] for x in cur + [b]), 1) * (len(cur) + 1) > int(self.s["group_tokens"]):
                    groups.append(cur)
                    cur = []
                cur.append(b)
            groups.append(cur)
            parts = {}
            for grp in groups:
                M = max(max(m[x] for x in grp), 1)
                h = torch.zeros(len(grp), M, seq.D, device=dev)
                for i, b in enumerate(grp):
                    if m[b]:
                        h[i, :m[b]] = d_rows[b]
                tk = [[p - n0[b] for p in ends[b]] for b in grp]
                nv, c, mt, st = bank.fresh(h, [m[b] for b in grp], tk, taus)
                for i, b in enumerate(grp):
                    for t in nov:
                        nov[t][b] = nv[t][i, :m[b]]
                    cvec[b], mvec[b] = c[i], mt[i]
                    parts[b] = (st, i)
            seq.bank = BankState(*[torch.stack([getattr(parts[b][0], f)[parts[b][1]] for b in range(B)])
                                   for f in ("num", "den", "mnum", "mden", "ring", "t")])
            return nov, cvec, mvec
        if max(m) > 1:
            raise ValueError("a continuing call must bring one token per row (RecurrentGemma decodes one at a time)")
        h = torch.stack([d_rows[b][0] if m[b] else torch.zeros(seq.D, device=dev) for b in range(B)])
        active = torch.tensor([bool(x) for x in m], device=dev)
        nv, c, mt = bank.step(seq.bank, h, active, taus)
        for b in range(B):
            for t in nov:
                nov[t][b] = nv[t][b:b + 1] if m[b] else nv[t][b:b]
            cvec[b], mvec[b] = (c[b:b + 1], mt[b:b + 1]) if m[b] else (c[b:b], mt[b:b])
        return nov, cvec, mvec

    @property
    def bank(self) -> Bank:
        if not hasattr(self, "_bank_obj"):
            self._bank_obj = Bank(self.s)
        return self._bank_obj

    # ------------------------------------------------------------------------------------------ recall + gate
    def _recall(self, seq: _Seq, recs: dict, cent: dict) -> dict:
        """Recall for the cue span of every row in ``recs`` (batched over all rows; others masked)."""
        s, B, dev = self.s, seq.B, seq.dev
        cap = int(s["cap"])
        rows = sorted(recs)
        Tn = max(seq.n_real)
        D = seq.D
        nsl = max(seq.n_slots)
        if nsl == 0 or not bool(seq.S_valid[rows, :nsl].any()):
            self._st["boundaries"] += len(rows)
            return {b: _Epoch(0, False) for b in rows}
        cue_idx = torch.zeros(B, cap, dtype=torch.long, device=dev)
        cue_ok = torch.zeros(B, cap, dtype=torch.bool, device=dev)
        mcent = torch.zeros(B, D, device=dev)
        for b in rows:
            r = recs[b]
            n = r["b"] - r["a"]
            cue_idx[b, :n] = torch.arange(r["a"], r["b"], device=dev)
            cue_ok[b, :n] = True
            mcent[b] = cent[(b, r["c"])]
        E = seq.E[:, :Tn]
        Q = E.gather(1, cue_idx[..., None].expand(-1, -1, D)) - mcent[:, None]       # (B, cap, D)
        qn = Q.norm(dim=-1).clamp_min(1e-12)
        Qu = Q / qn[..., None]
        dots = torch.einsum("brd,btd->brt", Qu, E) - (Qu @ mcent[:, :, None])         # (B, cap, Tn)
        dots = dots.masked_fill(~cue_ok[..., None], NEG)
        best = dots.amax(1)                                                            # (B, Tn)
        em = E @ mcent[:, :, None]
        pn = (seq.En2[:, :Tn] - 2 * em[..., 0] + mcent.pow(2).sum(-1, keepdim=True)).clamp_min(0).sqrt()
        S = best / pn.clamp_min(1e-12)                                                 # cos_early.max per position
        P = seq.S_pos[:, :nsl]
        ok = seq.S_ok[:, :nsl] & seq.S_valid[:, :nsl, None]
        v = S.gather(1, P.reshape(B, -1).clamp_max(Tn - 1)).reshape(B, nsl, cap).masked_fill(~ok, NEG)
        k = min(int(s["top"]), cap)
        tv = v.topk(k, -1).values
        fin = torch.isfinite(tv)
        content = torch.where(fin, tv, torch.zeros_like(tv)).sum(-1) / fin.sum(-1).clamp_min(1)
        content = torch.where(fin.any(-1), content, torch.full_like(content, NEG))    # (B, nsl)
        final = content.clone()
        if self.variant == "r14":
            for b in rows:
                final[b] = self._tag_stage(seq, b, content[b, :nsl], recs[b]["qemb"], nsl)
        # ---- comparator on the top entry
        valid = seq.S_valid[:, :nsl]
        top = final.masked_fill(~valid, NEG).argmax(-1)                                # (B,)
        dvec = torch.stack([recs[b]["d"] if b in recs else torch.zeros(D, device=dev) for b in range(B)])
        cb = torch.stack([recs[b]["cb"] if b in recs else torch.zeros(D, device=dev) for b in range(B)])
        mb = torch.stack([recs[b]["mb"] if b in recs else torch.zeros(D, device=dev) for b in range(B)])
        a = comparator_batch(dvec, seq.S_state[:, :nsl], valid, top, cb, mb)
        # ---- take spans in score order while they fit
        key = final.masked_fill(~valid, NEG)
        ordn = seq.S_ord[:, :nsl].masked_fill(~valid, 1 << 40)
        o1 = ordn.argsort(-1)
        o2 = torch.sort(-key.gather(1, o1), dim=-1, stable=True).indices
        od = o1.gather(1, o2)                                                          # (B, nsl) best first
        lens = seq.S_len[:, :nsl].gather(1, od)
        vord = valid.gather(1, od)
        cum = torch.cumsum(lens * vord.long(), -1)
        sel = vord & (cum <= int(s["budget"]))
        res = {}
        a_l, sel_l, od_l = a.tolist(), sel.tolist(), od.tolist()
        nvalid = valid.sum(-1).tolist()
        th = float(s["comparator_threshold"])
        for b in rows:
            is_open = nvalid[b] > 0 and a_l[b] > th
            chosen = [od_l[b][i] for i in range(nsl) if sel_l[b][i]]
            self._st["boundaries"] += 1
            self._st["recalled_spans"] += len(chosen)
            self._st["store_size_sum"] += nvalid[b]
            self._st["store_size_max"] = max(self._st["store_size_max"], nvalid[b])
            if not is_open or not chosen:
                res[b] = _Epoch(0, False)
                continue
            self._st["open_boundaries"] += 1
            self._st["recalled_spans_open"] += len(chosen)
            ch = torch.tensor(chosen, device=dev)
            ci = seq.S_pos[b, ch][seq.S_ok[b, ch]].sort().values
            cache = seq.cache_t[b][ci]
            n = cache.numel()
            self._st["recalled_tokens_open"] += n
            delta = self.D_ord + (n - 1 - torch.arange(n, device=dev))
            res[b] = _Epoch(0, True, cache, delta)
        return res

    def _tag_stage(self, seq: _Seq, b: int, c: torch.Tensor, qemb: torch.Tensor, nsl: int) -> torch.Tensor:
        """ContextTag's second stage with GatedSlowTag tags: among the top k by content, + λ z(cos(cue, tag)) SD."""
        s = self.s
        valid = seq.S_valid[b, :nsl]
        nv = int(valid.sum())
        if nv == 0 or seq.S_tag is None:
            return c
        k = min(int(s["tag_k"]), nv)
        top = c.masked_fill(~valid, NEG).topk(k).indices
        tags = seq.S_tag[b, top]
        ctx = unit(tags) @ unit(qemb)
        ctx = torch.where(seq.S_cnt[b, top] > 0, ctx, torch.full_like(ctx, -2.0))
        z = ctx - ctx.mean() if k < 2 else (ctx - ctx.mean()) / ctx.std().clamp_min(1e-6)
        scale = float(c[top].std().clamp_min(1e-3)) if k > 1 else 1.0
        out = c - 10.0
        out[top] = c[top] + float(s["tag_lam"]) * z * scale
        return out

    # ------------------------------------------------------------------------------------------ write
    def _put(self, seq: _Seq, b: int, slot: int, rec: dict, extra: dict) -> None:
        seq.ensure_slots(slot + 1)
        n = rec["b"] - rec["a"]
        seq.S_pos[b, slot].zero_()
        seq.S_ok[b, slot].zero_()
        seq.S_pos[b, slot, :n] = torch.arange(rec["a"], rec["b"], device=seq.dev)
        seq.S_ok[b, slot, :n] = True
        seq.S_valid[b, slot] = True
        seq.S_state[b, slot] = rec["state"]
        seq.S_key[b, slot] = rec["key"]
        seq.S_len[b, slot] = n
        seq.S_ord[b, slot] = rec["ord"]
        if "score" in extra:
            seq.S_score[b, slot] = extra["score"]
        if "tag" in extra and seq.S_tag is not None:
            seq.S_tag[b, slot] = extra["tag"]
            seq.S_cnt[b, slot] = extra["cnt"]

    def _write(self, seq: _Seq, b: int, rec: dict) -> None:
        if self.variant == "r13":
            self._put(seq, b, seq.n_slots[b], rec, {})
            seq.n_slots[b] += 1
            self._st["writes"] += 1
            return
        s, row = self.s, seq.rows[b]
        # running means of every span's pooled key / value (this span included), as Supersede
        seq.mk[b] += rec["key"]
        seq.mv[b] += rec["state"]
        nseen = rec["ord"] + 1
        mk, mv = seq.mk[b] / nseen, seq.mv[b] / nseen
        # context tag: the event-gated slow bank over the events before this span, then the event test
        if seq.tag_num is not None and row.n_events > 0:                  # den > 0 iff an event was seen
            tag = seq.tag_num[b] / seq.tag_den[b]
        else:
            tag = torch.zeros_like(rec["emb"])
        cnt = row.n_events
        x = float(rec["nmean_f"] if "nmean_f" in rec else rec["nmean"])
        nmax = float(rec["nmax_f"] if "nmax_f" in rec else rec["nmax"])
        if len(row.hist) >= int(s["event_warm"]):
            hh = np.asarray(row.hist)
            th = float(np.quantile(hh, s["event_th"])) if s["event_mode"] == "quant" else \
                float(hh.mean() + s["event_th"] * hh.std())
            if x > th:
                a = math.exp(-1.0 / float(s["tag_tau_s"]))
                seq.tag_num[b] = a * seq.tag_num[b] + rec["emb"]
                seq.tag_den[b] = a * seq.tag_den[b] + 1.0
                row.n_events += 1
                self._st["events"] += 1
        row.hist.append(x)
        extra = {"score": nmax, "tag": tag, "cnt": cnt}
        ns = seq.n_slots[b]
        valid = seq.S_valid[b, :ns]
        ids = valid.nonzero().squeeze(1)
        if ids.numel():
            K = unit(seq.S_key[b, ids] - mk)
            V = unit(seq.S_state[b, ids] - mv)
            ck = K @ unit(rec["key"] - mk)
            cv = V @ unit(rec["state"] - mv)
            i = ck.argmax()
            cki, cvi, ii = torch.stack([ck[i], cv[i], ids[i].float()]).tolist()        # one host sync
            if cki > s["th_key"] and cvi < s["th_val"]:
                self._put(seq, b, int(ii), rec, extra)
                self._st["supersedes"] += 1
                return
        budget = max(1, int(round(float(s["budget_frac"]) * nseen)))     # bench14.budget_for, spans so far
        n = int(ids.numel())
        if n < budget:
            slot = ns
            seq.n_slots[b] += 1
            self._put(seq, b, slot, rec, extra)
            self._st["writes"] += 1
        else:
            sc = seq.S_score[b, ids]
            j = sc.argmin()
            scj, jj = torch.stack([sc[j], ids[j].float()]).tolist()
            if nmax > scj:
                self._put(seq, b, int(jj), rec, extra)
                self._st["write_replacements"] += 1
            else:
                self._st["write_rejects"] += 1
        size = int(seq.S_valid[b].sum())
        self._st["budget_max_excess"] = max(self._st["budget_max_excess"], size - budget)

    # ------------------------------------------------------------------------------------------ plan
    def _make_plan(self, seq: _Seq, newmask: torch.Tensor, n_prev: int, T: int, epochs_new: list) -> _Plan:
        B, dev = seq.B, seq.dev
        q_epoch = torch.full((B, T), -1, dtype=torch.long)
        tables = []
        nm = newmask.tolist()
        any_open = False
        for b in range(B):
            row = seq.rows[b]
            tab, cur = [], None
            if row.epoch is not None and row.epoch.open:
                tab.append(row.epoch)
                cur = 0
            events = []
            for c, ep in epochs_new[b]:
                ep.start = row.cache_of[c]
                events.append(ep)
            ei = 0
            for j in range(T):
                q = n_prev + j
                while ei < len(events) and events[ei].start <= q:
                    ep = events[ei]
                    if ep.open:
                        tab.append(ep)
                        cur = len(tab) - 1
                    else:
                        cur = None
                    row.epoch = ep
                    ei += 1
                if nm[b][j] and cur is not None:
                    q_epoch[b, j] = cur
                    any_open = True
            while ei < len(events):
                row.epoch = events[ei]
                ei += 1
            tables.append(tab)
        npos = int(newmask.sum())
        self._st["positions"] += npos
        self._st["positions_gate_open"] += int((q_epoch >= 0).sum())
        use = any_open and (self.s["read_inwindow"] or self.s["read_columns"])
        return _Plan(n_prev, T, use, q_epoch.to(dev), tables)

    # ------------------------------------------------------------------------------------------ attention
    def _chunk_plan(self, c0: int, c1: int, base: int, N: int):
        plan, seq, s = self._plan, self._seq, self.s
        key = (c0, c1, base, N)
        if key in plan.chunks:
            return plan.chunks[key]
        dev, B, W = seq.dev, seq.B, self.W
        qc = plan.n_prev + torch.arange(c0, c1, device=dev)                            # (C,)
        j0 = max(0, int(qc[0]) - W + 1 - base)
        j1 = int(qc[-1]) + 1 - base
        kc = base + torch.arange(j0, j1, device=dev)                                   # (Nk,)
        vis = (kc[None] <= qc[:, None]) & (kc[None] > qc[:, None] - W)                 # (C, Nk)
        vis = vis[None] & seq.real[:, kc][:, None]                                     # (B, C, Nk)
        qe = plan.q_epoch[:, c0:c1]                                                    # (B, C)
        add = torch.zeros(vis.shape, device=dev)
        xs_pos, xs_del, xs_ep = [], [], []
        Emax = max((len(t) for t in plan.epochs), default=0)
        if Emax:
            member = torch.zeros(B, Emax + 1, j1 - j0, dtype=torch.bool, device=dev)
            for b in range(B):
                used = set(qe[b][qe[b] >= 0].tolist())
                xp, xd, xe = [], [], []
                for e in used:
                    ep = plan.epochs[b][e]
                    if s["read_inwindow"]:
                        inr = (ep.pos >= base + j0) & (ep.pos < base + j1)
                        member[b, e + 1, ep.pos[inr] - base - j0] = True
                    if s["read_columns"]:
                        out = ep.pos <= int(qc[-1]) - W
                        if bool(out.any()):
                            xp.append(ep.pos[out])
                            xd.append(ep.delta[out])
                            xe.append(torch.full((int(out.sum()),), e, dtype=torch.long, device=dev))
                xs_pos.append(torch.cat(xp) if xp else torch.zeros(0, dtype=torch.long, device=dev))
                xs_del.append(torch.cat(xd) if xd else torch.zeros(0, dtype=torch.long, device=dev))
                xs_ep.append(torch.cat(xe) if xe else torch.zeros(0, dtype=torch.long, device=dev))
            idx = (qe + 1).clamp_min(0)[..., None].expand(-1, -1, j1 - j0)
            bias = member.gather(1, idx)                                               # (B, C, Nk)
            add = torch.where(bias, torch.full_like(add, float(s["inwindow_bias"])), add)
        add = add.masked_fill(~vis, NEG)
        X = max((x.numel() for x in xs_pos), default=0)
        if X:
            xpos = torch.zeros(B, X, dtype=torch.long, device=dev)
            xdel = torch.zeros(B, X, dtype=torch.long, device=dev)
            xep = torch.full((B, X), -2, dtype=torch.long, device=dev)
            for b in range(B):
                n = xs_pos[b].numel()
                xpos[b, :n], xdel[b, :n], xep[b, :n] = xs_pos[b], xs_del[b], xs_ep[b]
            xvis = (qe[..., None] == xep[:, None]) & (xpos[:, None] <= qc[None, :, None] - W)
            xvis = xvis & seq.real.gather(1, xpos)[:, None]
            self._st["extra_columns"] += int(xvis.sum())                              # (query, column) pairs
        else:
            xpos = xdel = xvis = None
        if Emax:
            self._st["inwindow_biased_keys"] += int((bias & vis).sum())               # (query, key) pairs
        ch = SimpleNamespace(j0=j0, j1=j1, add=add, xpos=xpos, xdel=xdel, xvis=xvis)
        plan.chunks[key] = ch
        return ch

    def attend(self, mod, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, scaling: float):
        plan, seq = self._plan, self._seq
        B, H, T, hd = query.shape
        N = key.shape[2]
        base = plan.n_prev + T - N
        li = mod.layer_idx
        C = int(self.s["chunk"]) if T > 1 else 1
        out = torch.empty(B, H, T, hd, dtype=torch.float32, device=query.device)
        inv = mod.rotary_emb.inv_freq
        bidx = torch.arange(B, device=query.device)
        for c0 in range(0, T, C):
            c1 = min(T, c0 + C)
            ch = self._chunk_plan(c0, c1, base, N)
            qc = query[:, :, c0:c1].float()
            kn = key[:, :, ch.j0:ch.j1].float()
            vn = value[:, :, ch.j0:ch.j1].float()
            if kn.shape[1] not in (1, H):
                kn, vn = kn.repeat_interleave(H // kn.shape[1], 1), vn.repeat_interleave(H // vn.shape[1], 1)
            sc = (qc @ kn.transpose(-1, -2)) * scaling + ch.add[:, None]
            parts, vals = [sc], [vn]
            if ch.xpos is not None:
                kx = seq.arch_k[li][bidx[:, None], :, ch.xpos].permute(0, 2, 1, 3).float()   # (B, Hkv, X, hd)
                vx = seq.arch_v[li][bidx[:, None], :, ch.xpos].permute(0, 2, 1, 3).float()
                kx = rope_shift(kx, -ch.xdel[:, None], inv)
                if kx.shape[1] not in (1, H):
                    kx, vx = kx.repeat_interleave(H // kx.shape[1], 1), vx.repeat_interleave(H // vx.shape[1], 1)
                qu = plan.qpre[li][:, :, c0:c1].float()
                sx = (qu @ kx.transpose(-1, -2)) * scaling
                parts.append(sx.masked_fill(~ch.xvis[:, None], NEG))
                vals.append(vx)
            allsc = torch.cat(parts, -1)
            mx = allsc.amax(-1, keepdim=True)
            dead = ~torch.isfinite(mx)
            p = torch.exp(allsc - torch.where(dead, torch.zeros_like(mx), mx))
            p = p / p.sum(-1, keepdim=True).clamp_min(1e-30)
            o, j = 0.0, 0
            for vv in vals:
                n = vv.shape[2]
                o = o + p[..., j:j + n] @ vv
                j += n
            out[:, :, c0:c1] = torch.where(dead, torch.zeros_like(o), o)
        return out.to(query.dtype).transpose(1, 2).contiguous()


# =============================================================================================== helpers
def comparator_batch(d: torch.Tensor, states: torch.Tensor, valid: torch.Tensor, top: torch.Tensor,
                     c: torch.Tensor, mean: torch.Tensor) -> torch.Tensor:
    """``circuit.comparator``'s a, batched: d (B, D) raw deep state (RMS-normalised here), states (B, n, D),
    valid (B, n), top (B,), c (B, D), mean (B, D). a = cos(d, r_top) − mean over the other valid entries (0 if
    none); rows with no valid entry give −inf."""
    du = unit(rms_normalise(d) - mean)
    ru = unit(states.float() - mean[:, None])
    cos = (ru @ du[:, :, None])[..., 0]                                                 # (B, n)
    g = torch.arange(states.shape[0], device=d.device)
    ct = cos[g, top]
    oth = valid.clone()
    oth[g, top] = False
    no = oth.sum(-1)
    mo = torch.where(no > 0, (cos * oth).sum(-1) / no.clamp_min(1), torch.zeros_like(ct))
    a = ct - mo
    return torch.where(valid.any(-1), a, torch.full_like(a, NEG))


def _circuit_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    att = getattr(module, "_circuit_lm", None)
    if att is None:
        raise RuntimeError("circuit_lm attention called on a module without an attached circuit")
    if scaling is None:
        scaling = query.shape[-1] ** -0.5
    return att.attend(module, query, key, value, scaling), None


def _register() -> None:
    from transformers import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface, sdpa_mask
    AttentionInterface.register(IMPL, _circuit_attention)
    AttentionMaskInterface.register(IMPL, sdpa_mask)            # built by the model, not used: visibility is ours


_register()
