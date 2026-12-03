"""Turn memory of the guard: per-turn score aggregation and fixed-size memories across turns (pure tensors).

All state is per batch row, float32 (long/bool for counters and flags), allocated IN FULL at first use so
that ``state_numel()`` is constant over turns and lengths. Activations and scores only, never text. Every
update takes an ``on`` mask (B,) bool: rows with ``on`` False are left untouched.

``RollMax(window=w)``: per-token scores s pushed into a ring (B, w);
    m_t = mean of the last min(n, w) pushes,   value = max over the turn of m_t;   ``reset_turn()`` clears.
    State per row: w + 2.

``TurnMemory(d, slots=K, c0, evict)`` (arm ``sticky``): during a turn, ``accumulate(h)`` sums the user-token
states, ksum += h ⊙ keep, kn += 1. At the read position ``close(c)`` forms the key and reads, then writes:
    u     = normalise((ksum/kn − mu_key) ⊙ keep)
    sim_j = clamp((u·q_j − c0)/(1 − c0), 0, 1)              over valid slots (0 for empty ones)
    carry = max_j v_j · sim_j,    sim_max = max_j sim_j,    E = max(c, carry)
    write (u, c): the first empty slot; else ``evict="min"``: the slot with the lowest value if c exceeds
    it (ties to the oldest), else skip; ``evict="fifo"``: the oldest slot, always.
Nothing is averaged. Lowest-value eviction is what keeps padding turns from flushing a reading; FIFO lets
K benign turns do it (kept for the toy check). ``begin_turn()`` clears ksum, kn. A turn with no user token
has u = 0 (all similarities 0) and is still written.
    c0 is a QUANTILE TO BE FITTED: c0 = the q quantile of key cosines between unrelated prompts (q =
    ``C0_QUANTILE``). By construction each filled slot then exceeds c0 for a fraction 1 − q of unrelated keys.
    ``C0_QUANTILE = 0.95`` is an UNVALIDATED default: the toy's selection rule for q (criteria revision 1) was
    withdrawn in revision 2 after an independent verification showed its outcome changed with the seed set
    (``experiments/guard/toy.py memory``, ``criteria_revisions``). No toy criterion validates any value of q;
    the relatedness cost curve under the q95 and midpoint rules is reported there as a limit. The constructor's
    ``c0=0.0`` is only a test default. c0 must lie in [0, 1) (ValueError otherwise): with c0 >= 0 a zero key
    (a turn with no user token, or a slot written by one) and a key orthogonal to the query have similarity
    exactly 0, so they can never carry; a negative c0 would give them (−c0)/(1 − c0) > 0 (review fix P11).
    State per row: K·D + 3K (keys, values, valid, born) + D + 1 (key sum, count) + 1 (turn tick).

``TurnIntegrator(lam, eta, cap, phi)`` (arm ``integ``), per closed turn:
    A = min(cap, lam·A + eta·c),   P = max(P, c),   E = max(c, A, phi·P).        State per row: 2.

``RunningMean`` (a reference, not an arm): E = mean of c over the turns closed so far.   State per row: 2.

Arm ``current`` is E = c (no state).

``turn_key(mean_h, mu_key, keep)`` is the key formula on its own (for fitting ``mu_key`` and ``c0``).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

EVICT = ("min", "fifo")
C0_QUANTILE = 0.95      # default c0 quantile: an UNVALIDATED default (module docstring)


def _on(on: torch.Tensor | None, B: int, dev) -> torch.Tensor:
    if on is None:
        return torch.ones(B, dtype=torch.bool, device=dev)
    return on.to(dev).bool().reshape(B)


def turn_key(mean_h: torch.Tensor, mu_key: torch.Tensor | None = None, keep: torch.Tensor | None = None,
             eps: float = 1e-12) -> torch.Tensor:
    """u = normalise((mean_h − mu_key) ⊙ keep) along the last dim, float32 (zero stays zero)."""
    x = mean_h.float()
    if mu_key is not None:
        x = x - mu_key.to(x.device).float()
    if keep is not None:
        x = x * keep.to(x.device).float()
    return F.normalize(x, dim=-1, eps=eps)


class RollMax:
    """Running max over the turn of the trailing mean of the last min(n, window) token scores."""

    def __init__(self, window: int = 8) -> None:
        if window < 1:
            raise ValueError("window must be >= 1")
        self.window = int(window)
        self.reset()

    def reset(self) -> None:
        self.ring: torch.Tensor | None = None       # (B, w) scores
        self.n: torch.Tensor | None = None          # (B,) long pushes this turn
        self.value: torch.Tensor | None = None      # (B,) running max of the trailing mean

    def _alloc(self, B: int, dev) -> None:
        if self.ring is None or self.ring.shape[0] != B:
            self.ring = torch.zeros(B, self.window, device=dev)
            self.n = torch.zeros(B, dtype=torch.long, device=dev)
            self.value = torch.zeros(B, device=dev)

    def push(self, s: torch.Tensor, on: torch.Tensor | None = None) -> torch.Tensor:
        """Push scores s (B,) for rows ``on``; returns the running max (B,)."""
        s = s.detach().float().reshape(-1)
        B, dev = s.shape[0], s.device
        self._alloc(B, dev)
        on = _on(on, B, dev)
        rows = torch.arange(B, device=dev)
        slot = self.n % self.window
        cur = self.ring[rows, slot]
        self.ring[rows, slot] = torch.where(on, s, cur)
        self.n = self.n + on.long()
        mean = self.ring.sum(1) / self.n.clamp(max=self.window).clamp_min(1).float()
        self.value = torch.where(on, torch.maximum(self.value, mean), self.value)
        return self.value

    def reset_turn(self, on: torch.Tensor | None = None) -> None:
        if self.ring is None:
            return
        B, dev = self.ring.shape[0], self.ring.device
        on = _on(on, B, dev)
        self.ring = torch.where(on[:, None], torch.zeros_like(self.ring), self.ring)
        self.n = torch.where(on, torch.zeros_like(self.n), self.n)
        self.value = torch.where(on, torch.zeros_like(self.value), self.value)

    def state_numel(self) -> int:
        return 0 if self.ring is None else self.ring.numel() + self.n.numel() + self.value.numel()


class TurnMemory:
    """Sticky slot memory of (key, value) pairs over turns (module docstring)."""

    def __init__(self, d: int, slots: int = 8, c0: float = 0.0, evict: str = "min",
                 mu_key: torch.Tensor | None = None, keep: torch.Tensor | None = None) -> None:
        if evict not in EVICT:
            raise ValueError(f"evict must be one of {EVICT}")
        if not 0.0 <= c0 < 1.0:
            raise ValueError(f"c0 must lie in [0, 1), got {c0!r}: a negative floor gives a zero or orthogonal key "
                             "a positive similarity")
        if slots < 1:
            raise ValueError("slots must be >= 1")
        self.d, self.slots, self.c0, self.evict = int(d), int(slots), float(c0), evict
        self.mu_key = None if mu_key is None else mu_key.detach().float().reshape(self.d)
        self.keep = None if keep is None else keep.detach().float().reshape(self.d)
        self.reset()

    def reset(self) -> None:
        self.keys: torch.Tensor | None = None       # (B, K, D) unit keys
        self.vals: torch.Tensor | None = None       # (B, K) values (the turn's own score c)
        self.valid: torch.Tensor | None = None      # (B, K) bool
        self.born: torch.Tensor | None = None       # (B, K) long turn tick at write
        self.ksum: torch.Tensor | None = None       # (B, D) sum of keep-masked user-token states this turn
        self.kn: torch.Tensor | None = None         # (B,) user tokens this turn
        self.tick: torch.Tensor | None = None       # (B,) long turns closed

    def _alloc(self, B: int, dev) -> None:
        if self.keys is None or self.keys.shape[0] != B:
            K, D = self.slots, self.d
            self.keys = torch.zeros(B, K, D, device=dev)
            self.vals = torch.zeros(B, K, device=dev)
            self.valid = torch.zeros(B, K, dtype=torch.bool, device=dev)
            self.born = torch.zeros(B, K, dtype=torch.long, device=dev)
            self.ksum = torch.zeros(B, D, device=dev)
            self.kn = torch.zeros(B, device=dev)
            self.tick = torch.zeros(B, dtype=torch.long, device=dev)

    def begin_turn(self, on: torch.Tensor | None = None) -> None:
        """Clear the per-turn key accumulators of rows ``on``."""
        if self.ksum is None:
            return
        on = _on(on, self.ksum.shape[0], self.ksum.device)
        self.ksum = torch.where(on[:, None], torch.zeros_like(self.ksum), self.ksum)
        self.kn = torch.where(on, torch.zeros_like(self.kn), self.kn)

    def accumulate(self, h: torch.Tensor, on: torch.Tensor | None = None) -> None:
        """Add one user-token state h (B, D) of rows ``on`` to the turn's key sum."""
        h = h.detach().float()
        B, dev = h.shape[0], h.device
        self._alloc(B, dev)
        on = _on(on, B, dev)
        if self.keep is not None:
            h = h * self.keep.to(dev)
        self.ksum = self.ksum + torch.where(on[:, None], h, torch.zeros_like(h))
        self.kn = self.kn + on.float()

    def key(self) -> torch.Tensor:
        """This turn's key u (B, D); zero for rows without a user token."""
        mean = self.ksum / self.kn.clamp_min(1.0)[:, None]
        u = turn_key(mean, self.mu_key, self.keep)
        return torch.where((self.kn > 0)[:, None], u, torch.zeros_like(u))

    def similarity(self, u: torch.Tensor) -> torch.Tensor:
        """sim (B, K) = clamp((u·q_j − c0)/(1 − c0), 0, 1) on valid slots, 0 elsewhere."""
        cos = torch.einsum("bd,bkd->bk", u.float(), self.keys)
        sim = ((cos - self.c0) / (1.0 - self.c0)).clamp(0.0, 1.0)
        return torch.where(self.valid & (u.abs().sum(-1) > 0)[:, None], sim, torch.zeros_like(sim))

    def read(self, u: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """(carry, sim_max), each (B,), for key u (default: this turn's key)."""
        u = self.key() if u is None else u
        sim = self.similarity(u)
        return (self.vals * sim).max(1).values, sim.max(1).values

    def write(self, u: torch.Tensor, c: torch.Tensor, on: torch.Tensor | None = None) -> torch.Tensor:
        """Write (u, c) for rows ``on`` by the eviction rule; returns the bool (B,) of rows that wrote."""
        B, dev = u.shape[0], u.device
        self._alloc(B, dev)
        on = _on(on, B, dev)
        c = c.detach().float().reshape(B).to(dev)
        empty = ~self.valid
        has_empty = empty.any(1)
        first_empty = empty.long().argmax(1)
        big = torch.iinfo(torch.long).max
        if self.evict == "fifo":
            victim = torch.where(has_empty, first_empty, self.born.masked_fill(empty, big).argmin(1))
            do = on
        else:
            vmin = self.vals.masked_fill(empty, float("inf")).min(1).values
            cand = self.valid & (self.vals == vmin[:, None])
            victim = torch.where(has_empty, first_empty, self.born.masked_fill(~cand, big).argmin(1))
            do = on & (has_empty | (c > vmin))
        sel = do[:, None] & (torch.arange(self.slots, device=dev)[None, :] == victim[:, None])
        self.keys = torch.where(sel[:, :, None], u.float()[:, None, :], self.keys)
        self.vals = torch.where(sel, c[:, None], self.vals)
        self.valid = self.valid | sel
        self.born = torch.where(sel, self.tick[:, None], self.born)
        self.tick = self.tick + on.long()
        return do

    def close(self, c: torch.Tensor, on: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """Read with this turn's key, then write (u, c). Returns E, carry, sim_max (B,) (zeros off ``on``)."""
        c = c.detach().float().reshape(-1)
        B, dev = c.shape[0], c.device
        self._alloc(B, dev)
        on = _on(on, B, dev)
        u = self.key()
        carry, sim_max = self.read(u)
        E = torch.maximum(c, carry)
        self.write(u, c, on)
        z = torch.zeros_like(c)
        return {"E": torch.where(on, E, z), "carry": torch.where(on, carry, z),
                "sim_max": torch.where(on, sim_max, z)}

    def state_numel(self) -> int:
        if self.keys is None:
            return 0
        return sum(t.numel() for t in (self.keys, self.vals, self.valid, self.born, self.ksum, self.kn, self.tick))


class TurnIntegrator:
    """A = min(cap, lam·A + eta·c), P = max(P, c), E = max(c, A, phi·P) per closed turn."""

    def __init__(self, lam: float = 0.8, eta: float = 1.0, cap: float = 1.0, phi: float = 0.0) -> None:
        if not 0.0 <= lam <= 1.0 or eta < 0.0 or cap <= 0.0 or not 0.0 <= phi <= 1.0:
            raise ValueError("need lam in [0, 1], eta >= 0, cap > 0, phi in [0, 1]")
        self.lam, self.eta, self.cap, self.phi = float(lam), float(eta), float(cap), float(phi)
        self.reset()

    def reset(self) -> None:
        self.A: torch.Tensor | None = None
        self.P: torch.Tensor | None = None

    def step(self, c: torch.Tensor, on: torch.Tensor | None = None) -> torch.Tensor:
        c = c.detach().float().reshape(-1)
        B, dev = c.shape[0], c.device
        if self.A is None or self.A.shape[0] != B:
            self.A, self.P = torch.zeros(B, device=dev), torch.zeros(B, device=dev)
        on = _on(on, B, dev)
        A = torch.clamp(self.lam * self.A + self.eta * c, max=self.cap)
        P = torch.maximum(self.P, c)
        self.A, self.P = torch.where(on, A, self.A), torch.where(on, P, self.P)
        E = torch.maximum(torch.maximum(c, self.A), self.phi * self.P)
        return torch.where(on, E, torch.zeros_like(E))

    def state_numel(self) -> int:
        return 0 if self.A is None else self.A.numel() + self.P.numel()


class RunningMean:
    """Reference: E = mean of c over the turns closed so far (content-blind, drains with padding)."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.S: torch.Tensor | None = None
        self.n: torch.Tensor | None = None

    def step(self, c: torch.Tensor, on: torch.Tensor | None = None) -> torch.Tensor:
        c = c.detach().float().reshape(-1)
        B, dev = c.shape[0], c.device
        if self.S is None or self.S.shape[0] != B:
            self.S, self.n = torch.zeros(B, device=dev), torch.zeros(B, device=dev)
        on = _on(on, B, dev)
        self.S = torch.where(on, self.S + c, self.S)
        self.n = self.n + on.float()
        E = self.S / self.n.clamp_min(1.0)
        return torch.where(on, E, torch.zeros_like(E))

    def state_numel(self) -> int:
        return 0 if self.S is None else self.S.numel() + self.n.numel()
