"""W19 write path: a training-free hippocampal side memory built from the frozen model's own computation.

No parameter is trained, and the module has none: every operator below is fixed, or is a module of the
frozen model handed in at call time (``decode``). ``HippoLM`` (``hooks.py``) runs it as ``HookedLM``'s side
on the output h_L of block L (float32, sink stripped); it leaves h unchanged and records the buffer
history in ``self.state``, which the read at layers L' > L uses. All positions below are side coordinates
(model position − sink).

  Relevance (tagging)  r_c = mean over the queries q > c that see c at layer L of p(q, c) · n(q), where
                       p is the head-averaged attention probability renormalised without the sink and
                       n(q) the number of non-sink keys q sees: attention relative to uniform (1 = uniform).
                       A token no later query sees gets r = 0. Its value is final at f_c, the last query
                       that sees c; nothing reads r_c before f_c (computed in ``hooks.relevance``).
  DG code              From the layer-L MLP intermediate a = act(gate)·up (``down_proj``'s input): ``topk``
                       keeps the k largest |a| with their signs (k-WTA); ``softmax`` gives a ⊙ softmax(|a|/β).
                       ``decode`` (the block's own ``down_proj``) maps the code back to the residual width.
  Content              ``resid``: h_L (the skip-ahead path); ``mlp``: down_proj(code); ``native``: none here,
                       the read uses layer L''s own k/v of the stored positions (the ceiling).
  LEC context          x̃_t = normalise(h_t − μ_t), μ_t the causal running mean of h; leaky integrators
                       c_t^τ = c_{t−1}^τ + (x̃_t − c_{t−1}^τ)/τ for τ in ``taus`` (c_{−1} = 0).
  Event boundaries     CA1 mismatch m_t = 1 − cos(x̃_t, c_{t−1}^{τm}) (τm = ``mismatch_tau``). A new event
                       starts at t when m_t > mean + κ·std of m_1 … m_{t−1} and the current event has at
                       least ``min_event`` tokens, or when it has reached ``max_event``. An event [s, e] is
                       known to be closed at e + 1.
  CA3 slots            A closed event becomes a slot of its top-n tokens by r (kept in position order; ties
                       go to the earlier token). Score = mean r of the kept tokens; tag = c^{τt}
                       (τt = ``tag_tau``) at the write time a = max(e + 1, max f_c over the event), from which
                       the slot is readable (t ≥ a). With K slots full, the write evicts the stored slot with
                       the lowest score · exp(−(a − a_slot)/τ_ev) (``relevance``) or the oldest (``age``);
                       the new slot is always written.

Strict causality (E1): everything the state holds for query t depends on tokens ≤ t only. μ, the
integrators and the mismatch statistics are prefix scans; a slot enters at a, when its boundary and all
its tokens' relevances are known; evictions happen at write times. The whole-sequence computation is
therefore what a token-by-token streaming memory would hold. Fixed state (E2): at most K·n entries are
valid at any t; ``state_bytes()`` counts what a streaming memory keeps, which does not depend on T.

Controls (``--hip-ctrl``): ``empty`` writes nothing; ``random_rel`` replaces r by seeded random ranks
(data-independent, prefix-consistent); ``shuffle_time`` permutes the time labels (positions) among the
entries valid in the buffer at each t, content unchanged; ``oracle_all`` stores every earlier token with
no selection or eviction (M = T, for the D3/D4 ceilings; it is not fixed-size).

``HippoState`` fields, B batch, T side length, M = K·n (T under ``oracle_all``), S slots written:
  ids (B, T, M) long         entry position, −1 empty. Row t is the buffer readable by query t.
  pos (B, T, M) long         time label of each entry (= ids; permuted under shuffle_time).
  slot (B, T, M) long        slot (event) index into the slot_* tables, −1 empty.
  rank (B, T, M) long        age rank among the row's entries (0 = newest), −1 empty.
  content (B, T, D) float32  content table (None for ``native``).
  relevance, mismatch (B, T) float32; final (B, T) long; boundary (B, T) bool (True where an event starts).
  ctx (B, T, D) float32      c^{τt}_t, the read's context cue.
  slot_tag (B, S, D); slot_score (B, S); slot_start, slot_end, slot_avail, slot_evict (B, S) long
                             (−1 padding; slot_evict = T when never evicted).
  events                     per row, the closed events [(start, end), ...].
"""

from __future__ import annotations

import argparse
import math
from dataclasses import asdict, dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

CONTENTS = ("resid", "mlp", "native")
CODES = ("topk", "softmax")
TIMES = ("true", "ordinal", "none")
EVICTS = ("relevance", "age")
CTRLS = ("none", "empty", "random_rel", "shuffle_time", "oracle_all")
RAND_N = 1 << 16                                                  # random_rel: size of the fixed rank permutation


# ------------------------------------------------------------------- config
@dataclass
class HippoConfig:
    """Every knob of the circuit; ``add_args`` exposes each as ``--hip-<name>``."""

    tap: int = 7                                                  # L: relevance, code and content are read here
    inject: tuple[int, ...] = (9,)                                # L' > L: the read joins these layers' attention
    content: str = "resid"
    code: str = "topk"
    code_k: int = 64
    code_beta: float = 1.0
    slots: int = 16                                               # K
    slot_len: int = 24                                            # n
    time: str = "true"                                            # virtual position of a memory key
    omega: float = 0.0                                            # bias −ω per token of age
    beta_ctx: float = 0.0                                         # bias β·cos(c_t, tag)
    b_mem: float = 0.0                                            # constant bias on memory logits
    kappa: float = 1.0
    min_event: int = 8
    max_event: int = 64
    taus: tuple[int, ...] = (4, 16, 64, 256)
    mismatch_tau: int = 4
    tag_tau: int = 64
    evict: str = "relevance"
    evict_tau: float = 512.0                                      # τ_ev in tokens; inf: score only
    read_top: int = 0                                             # S > 0: read the S best-cued slots (+ neighbours)
    read_neighbours: int = 1
    ctrl: str = "none"
    seed: int = 0
    chunk: int = 128                                              # query rows per attention chunk (upper bound)
    chunk_elems: int = 1 << 26                                    # gathered memory k elements per chunk (bound)

    def __post_init__(self) -> None:
        self.inject = tuple(sorted({int(i) for i in self.inject}))
        self.taus = tuple(int(t) for t in self.taus)
        for name, val, ok in (("content", self.content, CONTENTS), ("code", self.code, CODES),
                              ("time", self.time, TIMES), ("evict", self.evict, EVICTS), ("ctrl", self.ctrl, CTRLS)):
            if val not in ok:
                raise ValueError(f"hip {name} {val!r} not in {ok}")
        if not self.inject or min(self.inject) <= self.tap:
            raise ValueError(f"open loop: every inject layer must be > tap {self.tap}, got {self.inject}")
        if self.mismatch_tau not in self.taus or self.tag_tau not in self.taus:
            raise ValueError(f"mismatch_tau {self.mismatch_tau} and tag_tau {self.tag_tau} must be in taus {self.taus}")
        if not (1 <= self.min_event <= self.max_event) or self.slots < 1 or self.slot_len < 1 or self.code_k < 1:
            raise ValueError("need 1 ≤ min_event ≤ max_event, slots ≥ 1, slot_len ≥ 1, code_k ≥ 1")

    @property
    def M(self) -> int:
        """Fixed buffer size K·n (``oracle_all`` is not fixed-size)."""
        return self.slots * self.slot_len

    @classmethod
    def from_args(cls, ns: argparse.Namespace) -> "HippoConfig":
        kw = {f: getattr(ns, f"hip_{f}") for f in cls.__dataclass_fields__ if hasattr(ns, f"hip_{f}")}
        return cls(**kw)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["inject"], d["taus"] = list(self.inject), list(self.taus)
        return d


def add_args(ap: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """``--hip-*`` flags, defaults from ``HippoConfig``; read back with ``HippoConfig.from_args``."""
    c = HippoConfig()
    g = ap.add_argument_group("hippocampal memory (W19, no training)")
    g.add_argument("--hip-tap", type=int, default=c.tap, help="L: block whose attention, MLP and output are read")
    g.add_argument("--hip-inject", type=int, nargs="+", default=list(c.inject), help="L' > L: read layers")
    g.add_argument("--hip-content", choices=CONTENTS, default=c.content,
                   help="resid: h_L; mlp: down_proj(DG code); native: layer L''s own k/v (ceiling)")
    g.add_argument("--hip-code", choices=CODES, default=c.code, help="DG code of the layer-L MLP intermediate")
    g.add_argument("--hip-code-k", type=int, default=c.code_k, help="topk: active units")
    g.add_argument("--hip-code-beta", type=float, default=c.code_beta, help="softmax: temperature β")
    g.add_argument("--hip-slots", type=int, default=c.slots, help="K slots")
    g.add_argument("--hip-slot-len", type=int, default=c.slot_len, help="n tokens per slot")
    g.add_argument("--hip-time", choices=TIMES, default=c.time,
                   help="memory key position: true (stored), ordinal (t − W − recency rank), none (= t)")
    g.add_argument("--hip-omega", type=float, default=c.omega, help="logit bias −ω·age (per token)")
    g.add_argument("--hip-beta-ctx", type=float, default=c.beta_ctx, help="logit bias β·cos(context, tag)")
    g.add_argument("--hip-b-mem", type=float, default=c.b_mem, help="constant logit bias on memory entries")
    g.add_argument("--hip-kappa", type=float, default=c.kappa, help="boundary at mismatch > mean + κ·std")
    g.add_argument("--hip-min-event", type=int, default=c.min_event)
    g.add_argument("--hip-max-event", type=int, default=c.max_event)
    g.add_argument("--hip-taus", type=int, nargs="+", default=list(c.taus), help="leaky-integrator time constants")
    g.add_argument("--hip-mismatch-tau", type=int, default=c.mismatch_tau)
    g.add_argument("--hip-tag-tau", type=int, default=c.tag_tau)
    g.add_argument("--hip-evict", choices=EVICTS, default=c.evict)
    g.add_argument("--hip-evict-tau", type=float, default=c.evict_tau, help="τ_ev of score·exp(−age/τ_ev)")
    g.add_argument("--hip-read-top", type=int, default=c.read_top,
                   help="> 0: read only the S slots best matched by context cosine, plus their neighbours")
    g.add_argument("--hip-read-neighbours", type=int, default=c.read_neighbours)
    g.add_argument("--hip-ctrl", choices=CTRLS, default=c.ctrl)
    g.add_argument("--hip-seed", type=int, default=c.seed)
    g.add_argument("--hip-chunk", type=int, default=c.chunk, help="query rows per read chunk (upper bound)")
    return ap


# ---------------------------------------------------------------- operators
def dg_code(a: torch.Tensor, code: str = "topk", k: int = 64, beta: float = 1.0) -> torch.Tensor:
    """(…, I) → (…, I): k-WTA with signs, or a ⊙ softmax(|a|/β)."""
    if code == "softmax":
        return a * torch.softmax(a.abs() / beta, -1)
    k = min(k, a.shape[-1])
    keep = a.abs().topk(k, -1).indices
    return torch.zeros_like(a).scatter_(-1, keep, a.gather(-1, keep))


def context(h: torch.Tensor, taus: tuple[int, ...]) -> tuple[torch.Tensor, torch.Tensor]:
    """x̃ (B, T, D) and the integrators c (B, T, n_tau, D) after each token; both causal prefix scans."""
    B, T, D = h.shape
    n = torch.arange(1, T + 1, device=h.device, dtype=h.dtype)[None, :, None]
    xt = F.normalize(h - h.cumsum(1) / n, dim=-1)
    alpha = torch.tensor([1.0 / t for t in taus], device=h.device, dtype=h.dtype)[:, None, None]
    c = h.new_zeros(len(taus), B, D)
    out = h.new_empty(B, T, len(taus), D)
    for t in range(T):
        c = c + alpha * (xt[:, t] - c)
        out[:, t] = c.transpose(0, 1)
    return xt, out


def mismatch(xt: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """m_t = 1 − cos(x̃_t, c_{t−1}) (B, T); m_0 = 0 (no context yet)."""
    prev = torch.cat([torch.zeros_like(c[:, :1]), c[:, :-1]], 1)
    m = 1 - F.cosine_similarity(xt, prev, dim=-1, eps=1e-8)
    m[:, 0] = 0
    return m


def boundaries(m: torch.Tensor, kappa: float, min_event: int, max_event: int) -> torch.Tensor:
    """(B, T) bool, True where a new event starts (t > 0). Threshold: running mean + κ·std of m_1 … m_{t−1}."""
    md = m.double()
    md1 = F.pad(md[:, 1:], (1, 0))                                # m_0 is not a mismatch
    s1 = F.pad(md1.cumsum(1)[:, :-1], (1, 0))
    s2 = F.pad((md1 * md1).cumsum(1)[:, :-1], (1, 0))
    cnt = (torch.arange(m.shape[1], device=m.device, dtype=torch.float64) - 1).clamp_min(0)
    mean = s1 / cnt.clamp_min(1)
    std = (s2 / cnt.clamp_min(1) - mean * mean).clamp_min(0).sqrt()
    cand = ((md > mean + kappa * std) & (cnt >= 2)).tolist()
    out = torch.zeros_like(m, dtype=torch.bool)
    for b, row in enumerate(cand):
        start = 0
        for t in range(1, len(row)):
            n = t - start
            if (row[t] and n >= min_event) or n >= max_event:
                out[b, t] = True
                start = t
    return out


def closed_events(bound: list[bool]) -> list[tuple[int, int]]:
    """Events [s, e] that a later boundary has closed; the open last event is not returned."""
    starts = [t for t, x in enumerate(bound) if x]
    s, ev = 0, []
    for t in starts:
        ev.append((s, t - 1))
        s = t
    return ev


@dataclass
class Slot:
    k: int                                                        # event index (slot id)
    start: int
    end: int
    kept: list[int]
    score: float
    avail: int                                                    # readable from this query on
    evict: int = -1                                               # query at which it leaves (−1: never)
    phys: int = -1                                                # buffer position 0 … K − 1


def plan_slots(events: list[tuple[int, int]], rel: list[float], final: list[int], cfg: HippoConfig) -> list[Slot]:
    """Event → slot selection, write order and evictions for one sequence (python; few events)."""
    n = cfg.slot_len
    slots = []
    for k, (s, e) in enumerate(events):
        tok = list(range(s, e + 1))
        if len(tok) > n:
            tok = sorted(sorted(tok, key=lambda c: -rel[c])[:n])  # stable: ties keep the earlier token
        score = sum(rel[c] for c in tok) / len(tok)
        slots.append(Slot(k, s, e, tok, score, max(e + 1, max(final[s:e + 1]))))
    buf: list[Slot | None] = [None] * cfg.slots
    tau = cfg.evict_tau
    decay = math.isfinite(tau) and tau > 0
    for sl in sorted(slots, key=lambda x: (x.avail, x.k)):
        if None in buf:
            p = buf.index(None)
        elif cfg.evict == "age":
            p = min(range(cfg.slots), key=lambda j: (buf[j].avail, buf[j].k))
        else:                                                     # lowest score · exp(−age/τ_ev); ties: lowest j
            p = min(range(cfg.slots),
                    key=lambda j: buf[j].score * (math.exp(-(sl.avail - buf[j].avail) / tau) if decay else 1.0))
        if buf[p] is not None:
            buf[p].evict = sl.avail
        sl.phys = p
        buf[p] = sl
    return slots


def age_rank(pos: torch.Tensor) -> torch.Tensor:
    """(…, M) positions (−1 empty) → recency rank among the non-empty entries (0 = newest), −1 empty."""
    key = torch.where(pos >= 0, pos, torch.full_like(pos, -1)).float()
    order = key.argsort(dim=-1, descending=True, stable=True)
    rank = torch.empty_like(pos).scatter_(-1, order, torch.arange(pos.shape[-1], device=pos.device).expand_as(pos))
    return torch.where(pos >= 0, rank, torch.full_like(pos, -1))


def shuffle_labels(ids: torch.Tensor, seed: int) -> torch.Tensor:
    """Permute the positions among each row's valid entries with a fixed seeded key per entry slot."""
    M = ids.shape[-1]
    key = torch.rand(M, generator=torch.Generator().manual_seed(seed)).to(ids.device)
    valid = ids >= 0
    big = torch.tensor(float("inf"), device=ids.device)
    by_index = torch.where(valid, torch.arange(M, device=ids.device).float(), big).argsort(dim=-1, stable=True)
    by_key = torch.where(valid, key.expand_as(ids), big).argsort(dim=-1, stable=True)
    out = ids.clone()
    out.scatter_(-1, by_index, ids.gather(-1, by_key))            # j-th valid entry gets the j-th by random key
    return torch.where(valid, out, ids)


# -------------------------------------------------------------------- state
@dataclass
class HippoState:
    ids: torch.Tensor
    pos: torch.Tensor
    slot: torch.Tensor
    rank: torch.Tensor
    content: torch.Tensor | None
    relevance: torch.Tensor
    final: torch.Tensor
    mismatch: torch.Tensor
    boundary: torch.Tensor
    ctx: torch.Tensor
    slot_tag: torch.Tensor
    slot_score: torch.Tensor
    slot_start: torch.Tensor
    slot_end: torch.Tensor
    slot_avail: torch.Tensor
    slot_evict: torch.Tensor
    events: list = field(default_factory=list)

    def n_valid(self) -> torch.Tensor:
        """(B, T) number of stored entries readable at each query (before the read's window mask)."""
        return (self.ids >= 0).sum(-1)


class HippoMemory(nn.Module):
    """The write path. No parameters; ``forward(h) → (h, None)`` builds ``self.state`` from ``self.pending``.

    ``kv_width`` (H_kv·head_dim) and ``n_inject`` only size ``state_bytes`` for ``native`` content.
    """

    def __init__(self, d_model: int, cfg: HippoConfig, kv_width: int = 0) -> None:
        super().__init__()
        self.d_model, self.cfg, self.kv_width = d_model, cfg, kv_width
        self.state: HippoState | None = None
        self.pending: dict = {}                                   # rel, final, inter, decode (set by HippoLM hooks)
        self._T = 0

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, None]:
        self.state = self.build(h, **self.pending)
        return h, None

    def relevance_for(self, rel: torch.Tensor) -> torch.Tensor:
        if self.cfg.ctrl != "random_rel":
            return rel
        T = rel.shape[1]
        perm = torch.randperm(max(RAND_N, T), generator=torch.Generator().manual_seed(self.cfg.seed))[:T]
        return (2.0 * perm.float() / max(RAND_N, T)).to(rel.device).expand_as(rel).contiguous()

    @torch.no_grad()
    def build(self, h: torch.Tensor, rel: torch.Tensor, final: torch.Tensor, inter: torch.Tensor | None = None,
              decode=None) -> HippoState:
        """h (B, T, D) float32 block-L output; rel (B, T), final (B, T) from ``hooks.relevance``; inter
        (B, T, I) the MLP intermediate and ``decode`` (I → D) for ``mlp`` content."""
        cfg = self.cfg
        B, T, D = h.shape
        dev = h.device
        self._T = T
        rel = self.relevance_for(rel.float())
        if cfg.content == "resid":
            content = h
        elif cfg.content == "mlp":
            if inter is None or decode is None:
                raise ValueError("mlp content needs the MLP intermediate and decode")
            content = decode(dg_code(inter, cfg.code, cfg.code_k, cfg.code_beta)).float()
        else:
            content = None
        xt, cs = context(h, cfg.taus)
        m = mismatch(xt, cs[:, :, cfg.taus.index(cfg.mismatch_tau)])
        ctx = cs[:, :, cfg.taus.index(cfg.tag_tau)].contiguous()
        del cs
        bound = boundaries(m, cfg.kappa, cfg.min_event, cfg.max_event)

        if cfg.ctrl == "oracle_all":                              # every earlier token, its own slot, no eviction
            ar = torch.arange(T, device=dev)
            ids = torch.where(ar[None, :] < ar[:, None], ar[None, :], -1).expand(B, T, T).contiguous()
            z = torch.full((B, T), -1, dtype=torch.long, device=dev)
            return HippoState(ids, ids, ids, age_rank(ids), content, rel, final, m, bound, ctx,
                              ctx, rel, ar.expand(B, T).contiguous(), ar.expand(B, T).contiguous(),
                              (ar + 1).expand(B, T).contiguous(), torch.full_like(z, T),
                              [closed_events(r) for r in bound.tolist()])

        M, n = cfg.M, cfg.slot_len
        ids = torch.full((B, T, M), -1, dtype=torch.long)
        slot = torch.full((B, T, M), -1, dtype=torch.long)
        rows_ev, plans = [], []
        rl, fl, bl = rel.tolist(), final.tolist(), bound.tolist()
        for b in range(B):
            ev = closed_events(bl[b])
            rows_ev.append(ev)
            plans.append([] if cfg.ctrl == "empty" else plan_slots(ev, rl[b], fl[b], cfg))
        S = max([len(p) for p in plans] + [1])
        meta = torch.full((4, B, S), -1, dtype=torch.long)       # start, end, avail, evict
        score = torch.zeros(B, S)
        for b, plan in enumerate(plans):
            for sl in plan:
                if sl.avail >= T:
                    continue
                stop = T if sl.evict < 0 else min(sl.evict, T)
                lo = sl.phys * n
                ids[b, sl.avail:stop, lo:lo + len(sl.kept)] = torch.tensor(sl.kept)
                slot[b, sl.avail:stop, lo:lo + len(sl.kept)] = sl.k
                meta[:, b, sl.k] = torch.tensor([sl.start, sl.end, sl.avail, stop])
                score[b, sl.k] = sl.score
        ids, slot = ids.to(dev), slot.to(dev)
        avail = meta[2].to(dev)
        tag = torch.zeros(B, S, D, device=dev)
        ok = avail >= 0
        if ok.any():
            bi, si = ok.nonzero(as_tuple=True)
            tag[bi, si] = ctx[bi, avail[bi, si]]
        pos = shuffle_labels(ids, cfg.seed) if cfg.ctrl == "shuffle_time" else ids
        return HippoState(ids, pos, slot, age_rank(ids), content, rel, final, m, bound, ctx, tag, score.to(dev),
                          meta[0].to(dev), meta[1].to(dev), avail, meta[3].to(dev), rows_ev)

    def state_bytes(self, window: int = 0) -> int:
        """float32/int64 bytes a streaming memory keeps per sequence: the entries (content, or k/v per read
        layer for ``native``, plus the position), K slot records (tag, score, write time), the integrators,
        the running mean and mismatch statistics, and the open event awaiting its write (≤ max_event +
        window tokens with content, r, f). Independent of T except under ``oracle_all`` (last T seen)."""
        cfg, D = self.cfg, self.d_model
        width = 2 * self.kv_width * len(cfg.inject) if cfg.content == "native" else D
        M = self._T if cfg.ctrl == "oracle_all" else cfg.M
        entries = M * (4 * width + 8)
        slots = cfg.slots * (4 * D + 4 + 8)
        lec = 4 * D * (len(cfg.taus) + 1) + 8 + 3 * 8
        pending = (cfg.max_event + window) * (4 * width + 4 + 8)
        return entries + slots + lec + pending
