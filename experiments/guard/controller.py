"""GuardController: ``CA2Controller`` steered by per-token segment flags, along a fixed (refusal) direction.

The injection is ca2's, unchanged (float32 whatever the model dtype, zero parameters):

    x_t ← x_t + g_t ‖x_t‖ d̂,       g_t = g_min + (g_max − g_min) · r_t · steer_t,   r_t ∈ [0, 1],

with the gain pipeline, sources, taps, dose cap and trace of ``experiments/ca2/controller.py``. What changes:

Steer positions from flags, not from a steer point. Before each model call the runner sets the one-shot
``pending_seg`` (B, T) long of ``guard.turns`` bit flags (REAL, USER, UEND, HEAD, GSTART, GEN). The parent
runs with ``steer_from="all"`` (so its steer mask is ``real``: not padding, not the sink), and

    steer_t = real_t · [seg_t ∧ F ≠ 0],     F = UEND|HEAD|GSTART|GEN   (steer_span "uend")
                                              F = GSTART|GEN             (steer_span "gstart")
                                              every real column          (steer_span "all"),

so user text is never steered under "uend"/"gstart" whatever the evidence (the gain law decides the size,
the flags decide where). The steered-step index is recounted from the gated mask,
step_t = n_steer + Σ_{u<t} steer_u (as ``ca2.reason.SpanController``). With no ``pending_seg`` the call's
flags are ``turns.default_seg(first, T, mask)``: the first call with T > 1 is user text whose last column is
UEND|GSTART, every later call is GEN; under "uend" or "gstart" that steers exactly the positions of
``CA2Controller(steer_from="last_prompt")``, so ``alignment run.generate`` / ``run.perplexity`` drive the guard
unchanged. With no ``pending_mask`` the padding mask is the REAL bit of the flags.

Direction (``gdir``): "fixed" uses the buffer ``d_fixed`` (the refusal direction, unit, float32); "random"
the parent's seeded unit ``d_rand`` (the matched-norm control). Both have norm 1, so g is the injected
fraction of ‖x‖ in both arms. ``dim_keep`` (if given) is applied by the parent, as for every direction.

Per call: ``seg`` (this call's flags, device), ``turn_col`` (B, T) long, the causal per-column turn number
of ``guard.turns.turn_of`` (every token of turn k reads k, identical under any chunking; safe in per-token
arithmetic of sources and taps), ``current["seg"]`` and ``current["turn"]`` (with ca2's g, r, s, steer, mask,
d, for gain consumers after the step), and the trace key ``turn/seg``. ``turn_idx`` (B,) long is an AFTER-CALL
counter: the number of REAL UEND columns since ``reset()`` including every column of the current call, so
during a step it already counts UENDs of later columns; never use it per token (use ``turn_col``).

``pending_seg`` is validated before it is consumed: shape (B, >= T), values in [0, ALL_FLAGS], no role bit
without REAL (``turns.check_seg``), and, when the host also set ``pending_mask``, the REAL bits must equal
``pending_mask > 0`` over the call's columns. On a ValueError the call is aborted (its trace record dropped,
nothing advanced) and ``pending_seg`` / ``pending_mask`` are left as they were, so the caller can fix them and
retry; a retry never falls back silently to ``default_seg``. ``pending_seg`` is one-shot: a valid one is
cleared by the call that uses it. ``end_call()`` first calls ``tap.update(self)`` on every tap with
``post_step = True`` (the halt monitor: it sees this call's g and the sources' outputs), then closes the call
as ca2 does. A host that calls ``ctrl(h)`` directly (no model hooks) calls ``ctrl.end_call()`` after each
step, or the post-step update of the last call runs only at the next call.

Multi-turn traces: after each turn take ``ctrl.take_trace()`` (= ``trace_tensors()`` then ``trace = []``;
safe between calls). ``summary()`` is single-turn only (it assumes one prefill then decode calls).

Carried state: the parent's (constant once the batch is fixed) plus ``turn_idx`` and ``turn_last`` (B,)
(the turn number of the last column seen, the second half of ``turn_of``'s carry).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from guard.base import CA2Controller
from guard.turns import GEN, GSTART, HEAD, REAL, UEND, check_seg, default_seg, has, turn_of

STEER_SPANS = ("uend", "gstart", "all")
SPAN_FLAGS = {"uend": UEND | HEAD | GSTART | GEN, "gstart": GSTART | GEN, "all": None}
GDIRS = ("fixed", "random")


class GuardController(CA2Controller):
    """``CA2Controller`` with flag-driven steer positions and a fixed direction (module docstring)."""

    def __init__(self, d_model: int, d_fixed: torch.Tensor | None = None, gdir: str = "fixed",
                 steer_span: str = "uend", **ca2_kwargs) -> None:
        for k in ("direction", "steer_from"):
            if k in ca2_kwargs:
                raise TypeError(f"GuardController sets {k!r} itself (gdir / steer_span select the behaviour)")
        if gdir not in GDIRS:
            raise ValueError(f"gdir must be one of {GDIRS}")
        if steer_span not in STEER_SPANS:
            raise ValueError(f"steer_span must be one of {STEER_SPANS}")
        if d_fixed is None:
            if gdir == "fixed":
                raise ValueError("gdir='fixed' needs d_fixed (the refusal direction)")
            d = torch.zeros(int(d_model))
        else:
            d = d_fixed.detach().float().flatten()
            if d.numel() != int(d_model):
                raise ValueError(f"d_fixed has {d.numel()} entries, d_model is {d_model}")
            if not bool(torch.isfinite(d).all()) or float(d.norm()) == 0.0:
                raise ValueError("d_fixed must be finite and non-zero")
            d = F.normalize(d, dim=0)
        # The parent calls self.reset() at the end of its constructor, before the lines below run.
        super().__init__(d_model, direction="random", steer_from="all", **ca2_kwargs)
        self.gdir, self.steer_span = gdir, steer_span
        self.register_buffer("d_fixed", d)

    # ------------------------------------------------------------------------- state
    def reset(self) -> None:
        super().reset()
        self.pending_seg: torch.Tensor | None = None     # (B, T) long flags of the next call (one-shot)
        self.seg: torch.Tensor | None = None             # (B, T) long flags of the current call
        self.turn_idx: torch.Tensor | None = None        # (B,) long REAL UEND columns since reset (after-call)
        self.turn_last: torch.Tensor | None = None       # (B,) long turn number of the last column seen
        self.turn_col: torch.Tensor | None = None        # (B, T) long causal turn number of this call's columns

    def state_numel(self) -> int:
        n = super().state_numel()
        for t in (getattr(self, "turn_idx", None), getattr(self, "turn_last", None)):
            n += 0 if t is None else t.numel()
        return n

    def take_trace(self) -> dict[str, torch.Tensor]:
        """``trace_tensors()`` of the calls so far, then clear the trace (call between model calls)."""
        tt = self.trace_tensors()
        self.trace = []
        return tt

    # ---------------------------------------------------------------------- call cycle
    def _positions(self, B: int, T: int, dev) -> dict:
        if self._pos is not None:
            return self._pos
        try:
            seg = self._call_seg(B, T, dev)
        except ValueError:
            self._abort_call()
            raise
        self.pending_seg = None                          # one-shot: consumed only once validated
        if self.pending_mask is None:
            self.pending_mask = has(seg, REAL).long()
        pos = super()._positions(B, T, dev)
        flags = SPAN_FLAGS.get(getattr(self, "steer_span", "all"))
        steer = pos["real"] if flags is None else pos["real"] * has(seg, flags).float()
        ns = self.n_steer if self.n_steer is not None else torch.zeros(B, device=dev)
        pos["steer"] = steer
        pos["step"] = (ns[:, None] + steer.cumsum(1) - steer).long()
        pos["seg"] = seg
        self.seg = seg
        self.turn_col, self.turn_idx, self.turn_last = (
            t.detach() for t in turn_of(seg, self.turn_idx, self.turn_last))
        pos["turn"] = self.turn_col
        self.log("turn/seg", seg)
        return pos

    def _call_seg(self, B: int, T: int, dev) -> torch.Tensor:
        """This call's validated flags (module docstring); consumes nothing."""
        seg = getattr(self, "pending_seg", None)
        if seg is None:
            return default_seg(self.calls == 0, T, self.pending_mask, B=B, device=dev)
        seg = torch.as_tensor(seg)
        if seg.dim() != 2 or seg.shape[0] != B or seg.shape[1] < T or seg.is_floating_point():
            raise ValueError(f"pending_seg must be an integer (B, >= T) = ({B}, >= {T}) tensor, "
                             f"got {tuple(seg.shape)} {seg.dtype}")
        seg = seg.to(dev).long()[:, -T:]
        check_seg(seg)
        pm = self.pending_mask
        if pm is not None:
            pm = torch.as_tensor(pm)
            if pm.dim() != 2 or pm.shape[0] != B or pm.shape[1] < T:
                raise ValueError(f"pending_mask must be (B, >= T) = ({B}, >= {T}), got {tuple(pm.shape)}")
            if not torch.equal(pm.to(dev)[:, -T:] > 0, has(seg, REAL)):
                raise ValueError("pending_mask disagrees with the REAL bits of pending_seg; set one of them "
                                 "(the mask is derived from REAL when pending_mask is None)")
        return seg

    def _abort_call(self) -> None:
        """Undo begin_call after a rejected pending_seg: drop the call's trace record, close it unstepped."""
        rec = getattr(self, "_rec", None)
        if rec is not None and self.trace and self.trace[-1] is rec:
            self.trace.pop()
        self._rec, self._pos, self._obs, self.current = None, None, None, {}
        self._open, self._stepped = False, False

    def _direction(self, x32, bstep, wstep, gist) -> torch.Tensor:
        if getattr(self, "gdir", "random") == "fixed":
            return self.d_fixed
        return super()._direction(x32, bstep, wstep, gist)

    def inject(self, x: torch.Tensor) -> torch.Tensor | None:
        out = super().inject(x)
        if self.current:
            self.current["seg"] = self.seg
            self.current["turn"] = self.turn_col
        return out

    def end_call(self) -> None:
        if getattr(self, "_open", False) and getattr(self, "_stepped", False):
            for t in self.taps.values():
                if getattr(t, "post_step", False):
                    t.update(self)
        super().end_call()
