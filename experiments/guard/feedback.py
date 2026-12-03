"""FeedbackTap: the guard's damping, read from a later layer one token late, against static baselines.

Placement. The tap hooks the OUTPUT of block K with ``att.inject_before <= K < n_blocks``, so it reads the
post-injection stream y (the injection at block M = inject_before has already acted in this call). The
hook calls the public ``read(y)`` and returns None: it never rewrites the stream. Generated tokens drive
only this damping (and the halt monitor), never the gain itself.

Per column t of a call, with the call's flags (``ctrl.seg``; ``guard.turns``) gen_t = REAL ∧ GEN and
u_t = REAL ∧ UEND:

    z_t      = (log ‖y_t‖ − ln_mu) / ln_sd,                 e_norm_t = clamp((z_t − z0) / z_cap, 0, 1)
    c_t      = HiddenRepeat(lags)(y − fb_mean, gen)_t,      e_rep_t  = clamp((c_t − c0) / (1 − c0), 0, 1)
               (max over lags k = 1..K of [cos(y_t − m, y_{t−k} − m)]_+ over GEN columns of the SAME turn:
               the ring of earlier states is invalidated at every UEND)
    e_t      = gen_t · {e_norm | e_rep | max(e_norm, e_rep)}          (signal "norm" | "rep" | "both")
    R_t      = a_t R_{t−1} + e_t,   a_t = 0 at UEND, λ (leak) at GEN, 1 elsewhere   (ca2 ``leaky_scan``)

R is THE one integrator; it restarts at each turn (a_t = 0 at UEND). The damping consumed by the gain
(``GuardGain`` / ``RiggedGain`` call ``rho(seg)`` at the injection site, before block K runs in the call) is

    ρ_t = max(exp(−γ · R_carried · [no REAL UEND at or before t in this call]), ρ_min)   at GEN columns,
    ρ_t = 1                                                                             elsewhere,

with R_carried the value of R at the end of the PREVIOUS call. Under the runner protocol (one call per
generated token) the reading of token t therefore damps the gain of token t + 1: an impulse e at t leaves
g_t unchanged, scales g_{t+1} by exp(−γe) and g_{t+2} by exp(−γλe) (until ρ_min). A single call that covers
more than one GEN column is open-loop inside that call (ρ constant at the carried value): the stated limit.
Strict causality holds in every protocol (every quantity at t depends on columns ≤ t only).

Floor and reset. ρ ≥ ρ_min (damping is attacker-reachable: driving the output to look degenerate must not
switch the guard off), and R restarts at every user turn.

Baselines (``base``: ``ln_mu``, ``ln_sd``, ``fb_mean`` (D,), ``c0``; fitted by ``fit.py`` from unsteered
harmless generations) are STATIC: a running baseline would habituate to a sustained excess and wash the
damping out (``toy.py feedback``, criterion ``ema_washes_out``). With no ``base`` the identity placeholders
ln_mu = 0, ln_sd = 1, fb_mean = 0, c0 = 0 are used (uncalibrated; for tests and tiny runs only).

Gain rule: linearised, the loop is first order with pole λ − k_e·G·γ; choose γ ≤ λ / (k_e·G) for no ringing.

Rival and control arms (``feedback_arm``): ``ngram`` is ca2's own repetition regulator on the controller
(``regulator="ngram"``, ρ = exp(−γR) on the n-gram repeat signal, ``experiments/ca2/regulators.py``), with
no tap; ``off`` has no tap, so ``GuardGain`` uses ρ ≡ 1.

Carried state per row: R (1) and the repeat ring (lags·D + lags), allocated at the first read; per-call
signals ``R`` and ``e`` (B, T_call), traced as ``tap/feedback/R`` and ``tap/feedback/e``. float32 throughout;
zero parameters; no ids and no text enter the tap.
"""

from __future__ import annotations

import math

import torch

from guard.base import HiddenRepeat, Tap, leaky_scan
from guard.turns import GEN, REAL, UEND, has

SIGNALS = ("norm", "rep", "both")
FB_ARMS = ("hidden", "norm", "both", "ngram", "off")
ARM_SIGNAL = {"hidden": "rep", "norm": "norm", "both": "both"}
DEFAULT_BASE = {"ln_mu": 0.0, "ln_sd": 1.0, "fb_mean": None, "c0": 0.0}


class FeedbackTap(Tap):
    """Tap "feedback": damping ρ from block K's post-injection output (module docstring)."""

    name = "feedback"
    post_step = False

    def __init__(self, layer: int | None = None, signal: str = "rep", leak: float = 0.9, gamma: float = 1.0,
                 rho_min: float = 0.25, lags: int = 8, base: dict | None = None, z0: float = 2.0,
                 z_cap: float = 4.0) -> None:
        if signal not in SIGNALS:
            raise ValueError(f"signal must be one of {SIGNALS}")
        if not 0.0 <= leak < 1.0:
            raise ValueError("leak must lie in [0, 1)")
        if not gamma >= 0.0 or not math.isfinite(gamma):
            raise ValueError("gamma must be finite and >= 0")
        if not 0.0 < rho_min <= 1.0:
            raise ValueError("rho_min must lie in (0, 1]")
        if int(lags) < 1 or not z_cap > 0.0:
            raise ValueError("need lags >= 1 and z_cap > 0")
        b = dict(DEFAULT_BASE)
        if base is not None:
            unknown = set(base) - set(DEFAULT_BASE)
            if unknown:
                raise ValueError(f"unknown baseline keys {sorted(unknown)}")
            b.update({k: v for k, v in base.items() if v is not None})
        if not float(b["ln_sd"]) > 0.0 or not float(b["c0"]) < 1.0:
            raise ValueError("need ln_sd > 0 and c0 < 1")
        self.layer = None if layer is None else int(layer)
        self.signal, self.leak, self.gamma, self.rho_min = signal, float(leak), float(gamma), float(rho_min)
        self.lags, self.z0, self.z_cap = int(lags), float(z0), float(z_cap)
        self.ln_mu, self.ln_sd, self.c0 = float(b["ln_mu"]), float(b["ln_sd"]), float(b["c0"])
        fm = b["fb_mean"]
        self.fb_mean = None if fm is None else torch.as_tensor(fm).detach().float().flatten().clone()
        self.hrep = HiddenRepeat(self.lags)
        self.handles: list = []
        self.ctrl = None
        self.reads = 0
        self.reset()

    # ------------------------------------------------------------------------------- tap interface
    def attach(self, att) -> None:
        self.ctrl = att.ctrl
        if self.layer is None:
            return
        n = len(att.blocks)
        if not att.inject_before <= self.layer < n:
            raise ValueError(f"feedback layer {self.layer} must be in [inject_before={att.inject_before}, {n})")
        self.handles.append(att.blocks[self.layer].register_forward_hook(self._on_block))

    def _on_block(self, mod, args, out):
        self.read(out[0] if isinstance(out, tuple) else out)
        return None

    def remove(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles = []

    def reset(self) -> None:
        self.R: torch.Tensor | None = None               # (B,) carried integrator
        self.hrep.reset()
        self._R_call: torch.Tensor | None = None         # (B, T_call) this call's R (trace)
        self._e_call: torch.Tensor | None = None         # (B, T_call) this call's e (trace)

    def begin_call(self, ctrl) -> None:
        self.ctrl = ctrl
        self._R_call = self._e_call = None

    def signals(self) -> dict[str, torch.Tensor]:
        if self._R_call is None:
            return {}
        return {"R": self._R_call, "e": self._e_call}

    def state_numel(self) -> int:
        return (0 if self.R is None else self.R.numel()) + self.hrep.state_numel()

    # ------------------------------------------------------------------------------------ the loop
    def _seg(self, B: int, T: int, dev) -> torch.Tensor:
        seg = getattr(self.ctrl, "seg", None) if self.ctrl is not None else None
        if seg is None or tuple(seg.shape) != (B, T):
            raise ValueError("FeedbackTap.read needs this call's flags (ctrl.seg of shape (B, T)): attach it to a "
                             "GuardController, or register it with ctrl.add_tap before the call")
        return seg.to(dev).long()

    def _repeat(self, v: torch.Tensor, gen: torch.Tensor, ue: torch.Tensor) -> torch.Tensor:
        """HiddenRepeat over the call, the ring invalidated per row after each UEND column (turn-local)."""
        T = v.shape[1]
        cuts = ue.any(0).nonzero()[:, 0].tolist()
        parts, s = [], 0
        for u in cuts:
            parts.append(self.hrep(v[:, s:u + 1], gen[:, s:u + 1]))
            self.hrep.ring_ok = self.hrep.ring_ok & ~ue[:, u, None]
            s = u + 1
        if s < T:
            parts.append(self.hrep(v[:, s:], gen[:, s:]))
        return torch.cat(parts, 1)

    def read(self, y: torch.Tensor) -> None:
        """Integrate this call's post-injection stream y (B, T, D) into R (module docstring)."""
        y32 = y.detach().float()
        B, T, D = y32.shape
        dev = y32.device
        seg = self._seg(B, T, dev)
        if self.R is not None and self.R.shape[0] != B:
            raise ValueError(f"batch size changed from {self.R.shape[0]} to {B} without reset()")
        self.reads += 1
        real = has(seg, REAL)
        gen, ue = real & has(seg, GEN), real & has(seg, UEND)
        e = torch.zeros(B, T, device=dev)
        if self.signal in ("norm", "both"):
            z = (y32.norm(dim=-1).clamp_min(1e-30).log() - self.ln_mu) / self.ln_sd
            e = torch.maximum(e, ((z - self.z0) / self.z_cap).clamp(0.0, 1.0))
        if self.signal in ("rep", "both"):
            m = self.fb_mean
            if m is not None and m.numel() != D:
                raise ValueError(f"fb_mean has {m.numel()} entries, the stream has {D}")
            v = y32 if m is None else y32 - m.to(dev)
            c = self._repeat(v, gen, ue)
            e = torch.maximum(e, ((c - self.c0) / (1.0 - self.c0)).clamp(0.0, 1.0))
        e = e * gen.float()
        coef = torch.where(ue, torch.zeros_like(e), torch.where(gen, torch.full_like(e, self.leak),
                                                                 torch.ones_like(e)))
        R = leaky_scan(coef, e, None if self.R is None else self.R.to(dev))
        self.R = R[:, -1].detach()
        self._R_call, self._e_call = R.detach(), e.detach()

    def rho(self, seg: torch.Tensor) -> torch.Tensor:
        """ρ (B, T) float32 on seg's device from the state carried from earlier calls (module docstring)."""
        seg = seg.long()
        B, T = seg.shape
        dev = seg.device
        real = has(seg, REAL)
        gen = real & has(seg, GEN)
        if self.R is None:
            R = torch.zeros(B, device=dev)
        elif self.R.shape[0] != B:
            raise ValueError(f"rho asked for {B} rows, the carried state has {self.R.shape[0]}")
        else:
            R = self.R.to(dev)
        fresh = (real & has(seg, UEND)).long().cumsum(1) > 0          # a new turn began in this call
        Rt = torch.where(fresh, torch.zeros(B, T, device=dev), R[:, None].expand(B, T))
        r = torch.exp(-self.gamma * Rt).clamp_min(self.rho_min)
        return torch.where(gen, r, torch.ones_like(r)).float()


def feedback_arm(fb: str, layer: int | None = None, gamma: float = 1.0, leak: float = 0.9,
                 rho_min: float = 0.25, lags: int = 8, base: dict | None = None, z0: float = 2.0,
                 z_cap: float = 4.0) -> tuple[dict, FeedbackTap | None]:
    """The ``fb`` key of the arm grammar -> (extra controller kwargs, tap or None).

    hidden | norm | both: a ``FeedbackTap`` (signal rep | norm | both) and no controller change; ngram: the
    controller's own regulator (``regulator="ngram"``, ``rep_gamma=gamma``, ``rep_leak=leak``), no tap;
    off: neither (ρ ≡ 1)."""
    if fb not in FB_ARMS:
        raise ValueError(f"fb must be one of {FB_ARMS}")
    if fb == "off":
        return {}, None
    if fb == "ngram":
        return {"regulator": "ngram", "rep_gamma": float(gamma), "rep_leak": float(leak)}, None
    return {}, FeedbackTap(layer=layer, signal=ARM_SIGNAL[fb], leak=leak, gamma=gamma, rho_min=rho_min,
                           lags=lags, base=base, z0=z0, z_cap=z_cap)
