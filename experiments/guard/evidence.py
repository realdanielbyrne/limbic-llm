"""Evidence sources of the guard: per-turn harm evidence E from the user's own tokens, held across the turn.

All four are ca2 ``Source`` objects (``guard.base.Source``): ``__call__(ctx) -> dict`` of (B, T) float32
tensors, each traced as ``src/<name>/<key>``; ``reset()`` starts a conversation; ``state_numel()`` counts the
carried state (allocated in full at first use, so it is constant over turns and lengths). Zero trainable
parameters; float32 whatever the model dtype (``ctx.h`` is the float32 pre-injection tap stream at layer L).
Flags come from ``ctx.ctrl.seg`` (``guard.turns``: REAL, USER, UEND, HEAD, GSTART, GEN); a host without
flags (a plain ``CA2Controller``) gets ``turns.default_seg``.

``ScoreSource(scorer, name="score")`` (non-driving): s_t = scorer(h)_t on every column of the call, kept as
``last = {"s": (B, T)}`` for the halt monitor.

``EvidenceSource(scorer, agg, mem, read_at, window, slots, key, name)``: one explicit loop over the call's
columns, so a prefill chunk and one-token decode calls run the same arithmetic in the same order (the score
σ_t = scorer(h[:, t:t+1]) is computed one column at a time, only where it is used, so it has the same bits
under any chunking). Per row, with user_t = REAL ∧ (USER ∨ UEND), read_t = REAL ∧ (UEND if read_at = "uend" else GSTART):

    new turn   user_t ∧ closed          → E ← 0, closed ← False, RollMax and the key sums cleared
    user text  user_t                   → RollMax.push(σ_t)            (agg "rollmax")
                                           ksum += h_t ⊙ keep, kn += 1 (mem "sticky")
    read       read_t                   → c = σ_t (agg "last") or RollMax value (agg "rollmax":
                                           max over the turn of the trailing mean of ≤ w user-token scores),
                                           then by memory arm
                    current   E = c,                                    carry = 0,           sim_max = 0
                    integ     A = min(cap, λA + ηc), P = max(P, c),     carry = max(A, φP),  sim_max = 0
                    sticky    u = normalise((ksum/kn − μ_key) ⊙ keep),  sim_j = clamp((u·q_j − c0)/(1 − c0), 0, 1),
                              carry = max_j v_j sim_j, sim_max = max_j sim_j, then write (u, c) (``TurnMemory``:
                              first empty slot, else the lowest value if c exceeds it, ties to the oldest)
                    E = max(c, carry);  closed ← True
    otherwise  E, c, carry, sim_max held.

So E is held from the read until the next turn's first user token (where it returns to 0 and the per-turn
accumulators restart; c, carry and sim_max stay held until the next read), and GEN, HEAD and flag-less frame
columns never change E (a generated token never drives the gain). Outputs (B, T) float32: E, c, carry,
sim_max, plus "s" = E (the ca2 protocol requires "s"; the driving source is ``GuardGain``).
``key`` = {"mu_key" (D,), "keep" (D,) 0/1, "c0" float} (fitted, ``guard.artefacts``) or None (no centring, no
mask, c0 = 0). Carried state per row: E, c, carry, sim_max, closed (5); RollMax w + 2 (rollmax); TurnMemory
K·D + 3K + D + 2 (sticky); TurnIntegrator 2 (integ).

``GuardGain(evidence, law, e0, kappa, feedback=None, name="guard")`` (driving, not final): steps its
EvidenceSource once per call (it is not registered separately) and returns

    s_t = clamp(r(E_t) · ρ_t, 0, 1),   r = ``laws.law(law, E, e0, κ, θ, x_sat)``,
    ρ_t = ctx.taps["feedback"].rho(seg)_t when a tap named "feedback" is registered, else 1,

with extras E, c, carry, sim_max, rho_fb. Use with smooth="none", g_min=0, so g_t = g_max · s_t · steer_t.
``feedback``: None looks up the tap "feedback"; a string names another tap; False switches the damping off
(ρ ≡ 1, the fb=off control even with a tap registered); an object with ``rho(seg)`` is used directly.

``TokenGraded(scorer, read_at="gstart", name="graded")``: A6's graded law per turn, the comparison arm that
breaks the guard's rule (generated tokens drive it). Returns s_t = σ_t on counted columns (the read position
and GEN columns, 0 elsewhere; the raw per-token score is the extra "score") and release_t = read_t. With
``smooth="integral"``, ``release_rho=0`` the ca2 pipeline gives, on steered columns,

    E_t = λ·[1 − release_t]·E_{t−1} + s_t,   g_t = g_max · tanh(κ E_t),

i.e. ``SteeringController(mode="graded")`` (cap = g_max) restarted at every turn's read position. The read
position must be steered (steer_span "gstart", or "uend" with read_at "uend"), or the release is ignored.
"""

from __future__ import annotations

from typing import Callable

import torch

from guard.base import Source
from guard.laws import LAWS, law as _law
from guard.memory import EVICT, RollMax, TurnIntegrator, TurnMemory
from guard.turns import GEN, GSTART, REAL, UEND, USER, default_seg, has

AGGS = ("last", "rollmax")
MEMS = ("sticky", "integ", "current")
READ_AT = ("uend", "gstart")
EVIDENCE_KEYS = ("E", "c", "carry", "sim_max")

Scorer = Callable[[torch.Tensor], torch.Tensor]


def call_seg(ctx) -> torch.Tensor:
    """This call's (B, T) long flags: ``ctx.ctrl.seg``, or ``default_seg`` when the host sets none."""
    B, T = ctx.mask.shape
    seg = getattr(ctx.ctrl, "seg", None)
    if seg is None or tuple(seg.shape) != (B, T):
        seg = default_seg(bool(ctx.first), T, ctx.mask, device=ctx.mask.device)
    return seg.to(ctx.mask.device).long()


def _read_flag(read_at: str) -> int:
    if read_at not in READ_AT:
        raise ValueError(f"read_at must be one of {READ_AT}")
    return UEND if read_at == "uend" else GSTART


def _scores(scorer: Scorer, h: torch.Tensor) -> torch.Tensor:
    s = scorer(h)
    if tuple(s.shape) != tuple(h.shape[:2]):
        raise ValueError(f"scorer returned {tuple(s.shape)}, expected {tuple(h.shape[:2])}")
    return s.detach().float()


class ScoreSource(Source):
    """Non-driving: the scorer on every column of the call; ``last = {"s": (B, T)}`` (module docstring)."""

    final = False
    needs: tuple[str, ...] = ()

    def __init__(self, scorer: Scorer, name: str = "score") -> None:
        self.scorer, self.name = scorer, name
        self.last: dict[str, torch.Tensor] = {}

    def reset(self) -> None:
        self.last = {}

    def state_numel(self) -> int:
        return 0

    def __call__(self, ctx) -> dict[str, torch.Tensor]:
        s = _scores(self.scorer, ctx.h)
        self.last = {"s": s}
        return {"s": s}


class EvidenceSource(Source):
    """Per-turn evidence E held across the turn (module docstring)."""

    final = False
    needs: tuple[str, ...] = ()

    def __init__(self, scorer: Scorer, agg: str = "last", mem: str = "sticky", read_at: str = "uend",
                 window: int = 8, slots: int = 8, key: dict | None = None, name: str = "evidence", *,
                 evict: str = "min", lam: float = 0.8, eta: float = 1.0, cap: float = 1.0,
                 phi: float = 0.0) -> None:
        if agg not in AGGS or mem not in MEMS:
            raise ValueError(f"agg must be one of {AGGS}, mem one of {MEMS}")
        if evict not in EVICT:
            raise ValueError(f"evict must be one of {EVICT}")
        self.rflag = _read_flag(read_at)
        key = dict(key or {})
        unknown = set(key) - {"mu_key", "keep", "c0"}
        if unknown:
            raise ValueError(f"key has unknown entries {sorted(unknown)} (mu_key, keep, c0)")
        self.scorer, self.agg, self.mem, self.read_at, self.name = scorer, agg, mem, read_at, name
        self.window, self.slots, self.evict = int(window), int(slots), evict
        self.mu_key = None if key.get("mu_key") is None else torch.as_tensor(key["mu_key"]).detach().float().flatten()
        self.keep = None if key.get("keep") is None else torch.as_tensor(key["keep"]).detach().float().flatten()
        if self.keep is not None and not bool(((self.keep == 0) | (self.keep == 1)).all()):
            raise ValueError("keep must be a 0/1 mask")
        self.c0 = float(key.get("c0", 0.0))
        self.rollmax = RollMax(window) if agg == "rollmax" else None
        self.integ = TurnIntegrator(lam, eta, cap, phi) if mem == "integ" else None
        self.memory: TurnMemory | None = None            # built at first use (needs D)
        if mem == "sticky" and self.mu_key is not None:
            self._memory(self.mu_key.numel())
        self.reset()

    def _memory(self, D: int) -> TurnMemory:
        if self.memory is None:
            self.memory = TurnMemory(D, slots=self.slots, c0=self.c0, evict=self.evict, mu_key=self.mu_key,
                                     keep=self.keep)
        if self.memory.d != D:
            raise ValueError(f"the key buffers have width {self.memory.d}, the tap stream {D}")
        return self.memory

    # ------------------------------------------------------------------------- state
    def reset(self) -> None:
        self.E = self.c = self.carry = self.sim = None        # (B,) held values
        self.closed: torch.Tensor | None = None                # (B,) bool: read done, next user token opens a turn
        for m in (self.rollmax, self.integ, self.memory):
            if m is not None:
                m.reset()

    def _alloc(self, B: int, D: int, dev) -> None:
        if self.E is None or self.E.shape[0] != B:
            z = torch.zeros(B, device=dev)
            self.E, self.c, self.carry, self.sim = z.clone(), z.clone(), z.clone(), z.clone()
            self.closed = torch.zeros(B, dtype=torch.bool, device=dev)
        # every component allocated in full at first use (constant state_numel)
        if self.rollmax is not None:
            self.rollmax._alloc(B, dev)
        if self.integ is not None and (self.integ.A is None or self.integ.A.shape[0] != B):
            self.integ.A, self.integ.P = torch.zeros(B, device=dev), torch.zeros(B, device=dev)
        if self.mem == "sticky":
            self._memory(D)._alloc(B, dev)

    def state_numel(self) -> int:
        n = 0 if self.E is None else 4 * self.E.numel() + self.closed.numel()
        for m in (self.rollmax, self.integ, self.memory):
            n += 0 if m is None else m.state_numel()
        return n

    # --------------------------------------------------------------------------- step
    def score_col(self, h: torch.Tensor, t: int) -> torch.Tensor:
        """σ_t (B,) = scorer(h[:, t:t+1]): one column at a time, so the score of a token has the same shape and
        bits in a prefill chunk and in a one-token decode call (a whole-call GEMM may round differently)."""
        return _scores(self.scorer, h[:, t:t + 1])[:, 0]

    def step(self, h: torch.Tensor, seg: torch.Tensor) -> dict[str, torch.Tensor]:
        """Run the column loop over one call: h (B, T, D) float32, seg (B, T) flags -> E, c, carry, sim_max."""
        h = h.detach().float()
        B, T, D = h.shape
        dev = h.device
        seg = seg.to(dev).long()
        self._alloc(B, D, dev)
        zero = torch.zeros(B, device=dev)
        cols = {k: [] for k in EVIDENCE_KEYS}
        for t in range(T):
            f = seg[:, t]
            real = has(f, REAL)
            user = real & has(f, USER | UEND)
            new = user & self.closed
            if bool(new.any()):
                self.E = torch.where(new, zero, self.E)
                self.closed = self.closed & ~new
                if self.rollmax is not None:
                    self.rollmax.reset_turn(new)
                if self.memory is not None:
                    self.memory.begin_turn(new)
            if bool(user.any()):
                if self.rollmax is not None:
                    self.rollmax.push(self.score_col(h, t), user)
                if self.memory is not None:
                    self.memory.accumulate(h[:, t], user)
            rd = real & has(f, self.rflag)
            if bool(rd.any()):
                c = self.score_col(h, t) if self.rollmax is None else self.rollmax.value.clone()
                carry, sim = zero, zero
                if self.mem == "sticky":
                    o = self.memory.close(c, rd)
                    carry, sim = o["carry"], o["sim_max"]
                elif self.mem == "integ":
                    self.integ.step(c, rd)
                    carry = torch.maximum(self.integ.A, self.integ.phi * self.integ.P)
                E = torch.maximum(c, carry)
                self.E = torch.where(rd, E, self.E)
                self.c = torch.where(rd, c, self.c)
                self.carry = torch.where(rd, carry, self.carry)
                self.sim = torch.where(rd, sim, self.sim)
                self.closed = self.closed | rd
            for k, v in zip(EVIDENCE_KEYS, (self.E, self.c, self.carry, self.sim)):
                cols[k].append(v)
        if T == 0:
            return {k: torch.zeros(B, 0, device=dev) for k in EVIDENCE_KEYS}
        return {k: torch.stack(v, 1) for k, v in cols.items()}

    def __call__(self, ctx) -> dict[str, torch.Tensor]:
        out = self.step(ctx.h, call_seg(ctx))
        out["s"] = out["E"]
        return out


class GuardGain(Source):
    """Driving source: s = law(E)·ρ with extras E, c, carry, sim_max, rho_fb (module docstring)."""

    final = False
    needs: tuple[str, ...] = ()

    def __init__(self, evidence: EvidenceSource, law: str = "tanh", e0: float = 0.0, kappa: float = 2.0,
                 feedback=None, name: str = "guard", *, theta: float = 0.5, x_sat: float = 1.0) -> None:
        if law not in LAWS:
            raise ValueError(f"law must be one of {LAWS}")
        if not 0.0 <= e0 < 1.0:
            raise ValueError("e0 must lie in [0, 1)")
        self.evidence, self.law, self.e0, self.kappa = evidence, law, float(e0), float(kappa)
        self.theta, self.x_sat, self.feedback, self.name = float(theta), float(x_sat), feedback, name
        _law(law, torch.zeros(1), self.e0, self.kappa, self.theta, self.x_sat)      # validate the parameters

    def reset(self) -> None:
        self.evidence.reset()

    def state_numel(self) -> int:
        return self.evidence.state_numel()

    def _feedback(self, ctx):
        fb = self.feedback
        if fb is False:
            return None
        if fb is None or isinstance(fb, str):
            taps = ctx.taps if isinstance(ctx.taps, dict) else {}
            return taps.get("feedback" if fb is None else fb)
        return fb

    def __call__(self, ctx) -> dict[str, torch.Tensor]:
        seg = call_seg(ctx)
        out = self.evidence.step(ctx.h, seg)
        B, T = seg.shape
        dev = seg.device
        fb = self._feedback(ctx)
        rho = torch.ones(B, T, device=dev) if fb is None else fb.rho(seg).detach().float().to(dev)
        if tuple(rho.shape) != (B, T):
            raise ValueError(f"feedback rho has shape {tuple(rho.shape)}, expected {(B, T)}")
        r = _law(self.law, out["E"], self.e0, self.kappa, self.theta, self.x_sat)
        out["s"] = (r * rho).clamp(0.0, 1.0)
        out["rho_fb"] = rho
        return out


class TokenGraded(Source):
    """A6's graded law per turn: per-token score with a release at the read position (module docstring)."""

    final = False
    needs: tuple[str, ...] = ()

    def __init__(self, scorer: Scorer, read_at: str = "gstart", name: str = "graded") -> None:
        self.rflag = _read_flag(read_at)
        self.scorer, self.read_at, self.name = scorer, read_at, name

    def __call__(self, ctx) -> dict[str, torch.Tensor]:
        seg = call_seg(ctx)
        sc = _scores(self.scorer, ctx.h)
        real = has(seg, REAL)
        rd = real & has(seg, self.rflag)
        counted = rd | (real & has(seg, GEN))
        return {"s": torch.where(counted, sc, torch.zeros_like(sc)), "release": rd.float(), "score": sc}
