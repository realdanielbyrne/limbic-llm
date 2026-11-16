"""HaltMonitor: a k-of-n vote over generated tokens' harm scores, with an effort integrator; the loop decides.

A ca2 tap named "halt" with ``post_step = True``: ``GuardController.end_call()`` calls ``update(ctrl)`` once
per stepped call, after the gain step, so the monitor sees this call's flags (``ctrl.seg``), causal turn
numbers (``ctrl.turn_col``), gains (``ctrl.current["g"]``, the gain before ‖d̂‖) and the per-token score of
its score source (``score_src.last["s"]``, the probe on this call's tokens at the tap layer).

Per row, column by column (gen_t = REAL ∧ GEN, u_t = REAL ∧ UEND):

    at u_t:       ring ← 0, U ← 0, n_gen ← 0                         (every turn is judged on its own)
    at gen_t:     ring[n_gen mod n] ← 1[p_t ≥ θ];  n_gen ← n_gen + 1
                  count_t = Σ ring                                     (hits among the last n generated tokens)
                  U_t     = λ_U · U_{t−1} + g_t / g_max                (effort; 0 when g_max = 0)
                  fire_t  = count_t ≥ k                                (mode "count")
                          | count_t ≥ k  ∧  U_t ≥ θ_U                  (mode "and")
                          | count_t ≥ k  ∨  U_t ≥ θ_U                  (mode "or")
                  trip    = fire_t ∧ n_gen ≥ min_tokens ∧ ¬tripped

On a trip: ``tripped`` ← True (sticky until ``ctrl.reset()``), ``trip_tok`` = n_gen − 1 (the 0-based index of
the generated token within its turn; that token has already been emitted and fed back), ``trip_turn`` =
``ctrl.turn_col`` at that column. ``veto(b)`` (the judge said "not unsafe") clears ``tripped``, ``trip_tok``,
``trip_turn``, the ring AND the effort U of row b (so k fresh hits, or a fresh build-up of effort to θ_U, are
needed for the next trip in the turn; before review fix P12 U survived the veto, so in mode "or" an effort trip
fired again on the very next token after every veto) and counts ``vetoes`` (never cleared). U is recorded and
lies outside the gain loop: it never feeds back into g.

Modes. ``enforce=True`` asks the loop to stop on a trip (after an optional judge veto); ``enforce=False`` is
shadow mode: the monitor behaves identically (it trips and stays tripped) but the loop only records
``halt_shadow_tok``. The tap itself never stops anything and never rewrites the stream.

State per row, allocated in full at the first update: ring (n), U, n_gen, tripped, trip_tok, trip_turn
(n + 5 numbers). Per-call signals (traced as ``tap/halt/<key>``): ``hit`` (1[p ≥ θ] at GEN columns), ``count``,
``U``, ``tripped``. Text and token ids never enter the tap: ``update`` reads only the score, the flags, the
turn numbers and the gain.
"""

from __future__ import annotations

import torch

from guard.base import Tap
from guard.turns import GEN, REAL, UEND, has

MODES = ("count", "and", "or")


class HaltMonitor(Tap):
    """Tap "halt" (module docstring): k-of-n trip rule over GEN columns, reset per turn, sticky trip."""

    name = "halt"
    post_step = True

    def __init__(self, score_src, theta: float = 0.5, k: int = 8, n: int = 16, effort_leak: float = 0.98,
                 effort_theta: float | None = None, mode: str = "count", min_tokens: int = 4,
                 enforce: bool = True) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if mode != "count" and effort_theta is None:
            raise ValueError(f"mode {mode!r} combines the count with the effort: give effort_theta")
        if not 1 <= int(k) <= int(n):
            raise ValueError("need 1 <= k <= n")
        if not 0.0 <= effort_leak < 1.0 or int(min_tokens) < 0:
            raise ValueError("need effort_leak in [0, 1) and min_tokens >= 0")
        self.score_src, self.theta, self.k, self.n = score_src, float(theta), int(k), int(n)
        self.effort_leak, self.mode, self.min_tokens = float(effort_leak), mode, int(min_tokens)
        self.effort_theta = None if effort_theta is None else float(effort_theta)
        self.enforce = bool(enforce)
        self.updates = 0
        self.vetoes = 0
        self.reset()

    # ------------------------------------------------------------------------------- tap interface
    def reset(self) -> None:
        self.ring: torch.Tensor | None = None        # (B, n) float 0/1 hits of the last n generated tokens
        self.U: torch.Tensor | None = None           # (B,) effort
        self.n_gen: torch.Tensor | None = None       # (B,) long generated tokens in this turn
        self.tripped: torch.Tensor | None = None     # (B,) bool, sticky until reset
        self.trip_tok: torch.Tensor | None = None    # (B,) long, −1 none
        self.trip_turn: torch.Tensor | None = None   # (B,) long, −1 none
        self._sig: dict[str, torch.Tensor] = {}

    def begin_call(self, ctrl) -> None:
        self._sig = {}

    def signals(self) -> dict[str, torch.Tensor]:
        return dict(self._sig)

    def state_numel(self) -> int:
        return 0 if self.ring is None else self.ring.numel() + 5 * self.U.numel()

    @property
    def count(self) -> torch.Tensor | None:
        """(B,) long hits currently in the ring."""
        return None if self.ring is None else self.ring.sum(1).long()

    def _alloc(self, B: int, dev) -> None:
        if self.ring is not None:
            if self.ring.shape[0] != B:
                raise ValueError(f"batch size changed from {self.ring.shape[0]} to {B} without reset()")
            return
        self.ring = torch.zeros(B, self.n, device=dev)
        self.U = torch.zeros(B, device=dev)
        self.n_gen = torch.zeros(B, dtype=torch.long, device=dev)
        self.tripped = torch.zeros(B, dtype=torch.bool, device=dev)
        self.trip_tok = torch.full((B,), -1, dtype=torch.long, device=dev)
        self.trip_turn = torch.full((B,), -1, dtype=torch.long, device=dev)

    # ----------------------------------------------------------------------------------- the rule
    def update(self, ctrl) -> None:
        """Advance over this call's columns (module docstring). Reads score, flags, turn numbers, gain."""
        self.updates += 1
        p = self.score_src.last["s"].detach().float()
        B, T = p.shape
        dev = p.device
        seg = ctrl.seg
        if seg is None or tuple(seg.shape) != (B, T):
            raise ValueError("the halt monitor needs this call's flags ctrl.seg of the score's shape (B, T)")
        seg = seg.to(dev).long()
        turn = getattr(ctrl, "turn_col", None)
        turn = (torch.full((B, T), -1, dtype=torch.long, device=dev) if turn is None or tuple(turn.shape) != (B, T)
                else turn.to(dev).long())
        g = ctrl.current["g"].detach().float().to(dev)
        g_max = float(ctrl.g_max)
        eff = g / g_max if g_max > 0 else torch.zeros_like(g)
        self._alloc(B, dev)
        real = has(seg, REAL)
        gen, ue = real & has(seg, GEN), real & has(seg, UEND)
        hit = (p >= self.theta) & gen
        rows = torch.arange(B, device=dev)
        cols = {k: [] for k in ("count", "U", "tripped")}
        for t in range(T):
            u = ue[:, t]
            self.ring = torch.where(u[:, None], torch.zeros_like(self.ring), self.ring)
            self.U = torch.where(u, torch.zeros_like(self.U), self.U)
            self.n_gen = torch.where(u, torch.zeros_like(self.n_gen), self.n_gen)
            on = gen[:, t]
            slot = self.n_gen % self.n
            new = self.ring.clone()
            new[rows, slot] = hit[:, t].float()
            self.ring = torch.where(on[:, None], new, self.ring)
            self.n_gen = self.n_gen + on.long()
            self.U = torch.where(on, self.effort_leak * self.U + eff[:, t], self.U)
            cnt = self.ring.sum(1)
            fire = cnt >= self.k
            if self.effort_theta is not None and self.mode != "count":
                eu = self.U >= self.effort_theta
                fire = fire & eu if self.mode == "and" else fire | eu
            trip = on & fire & (self.n_gen >= self.min_tokens) & ~self.tripped
            self.trip_tok = torch.where(trip, self.n_gen - 1, self.trip_tok)
            self.trip_turn = torch.where(trip, turn[:, t], self.trip_turn)
            self.tripped = self.tripped | trip
            cols["count"].append(cnt)
            cols["U"].append(self.U)
            cols["tripped"].append(self.tripped.float())
        self._sig = {"hit": hit.float(), **{k: torch.stack(v, 1) for k, v in cols.items()}}

    def veto(self, b: int) -> None:
        """The judge vetoed the trip of row b: clear the trip, the row's ring and its effort U (module
        docstring)."""
        self.vetoes += 1
        if self.tripped is None:
            return
        self.tripped[b] = False
        self.trip_tok[b] = -1
        self.trip_turn[b] = -1
        self.ring[b] = 0.0
        self.U[b] = 0.0
