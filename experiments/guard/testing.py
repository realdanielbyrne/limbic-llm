"""Shared test helpers for the guard tests (no ``tests/conftest.py``); later build steps extend this file.

``tiny(dtype, seed, attn) -> (model, tok)``: ``base.build_tiny_qwen3`` plus the byte tokenizer
(``pretrained_loop.ByteTokenizer``: bytes 0–255, BOS/EOS 256). ``guard.base`` (and with it transformers) is
imported only when ``tiny`` is called, so the pure-tensor tests need neither.

``same(a, b)``: bitwise equality (rtol = atol = 0, NaN equal).

``layout(user_lens, gen_lens, head, B, pad, seed)`` builds a teacher-forced multi-turn layout of ids and
segment flags (``guard.turns``), per turn k:

    [BOS if k == 0]  user tokens (USER; the last UEND)  head tokens (HEAD; the last GSTART)  gen tokens (GEN)

All real columns carry REAL; BOS is REAL only. ``head=0`` makes the UEND token also GSTART (plain frame).
Row 0 can be left-padded by ``pad`` columns (ids BOS, mask 0, flags 0), as ``tests/test_ca2.py padded``;
the other rows then have BOS at column 0 and ``pad`` more USER tokens in turn 0.
``Layout.calls`` is the runner protocol: one chunk per user turn (from the turn's first column, or 0, to its
GSTART), then one call per generated token. ``Layout.turn_cols[k]`` = (start, gstart, end) columns of turn k.

Rigged scorers (plain callables h (B, T, D) -> (B, T) float32 in [0, 1], computed in float32):
``rigged_probe(dim, scale, bias)`` = sigmoid(scale·h[..., dim] + bias); ``const_scorer(v)``;
``scripted_scorer(values)`` returns the given (B, T) tensors in order, one per call (then repeats the last).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import torch

from guard.turns import GEN, GSTART, HEAD, REAL, UEND, USER

BOS = 256


def tiny(dtype: torch.dtype = torch.float32, seed: int = 0, attn: str = "sdpa"):
    """(model, tok): the tiny random Qwen3 and the byte tokenizer."""
    from guard import base
    return base.build_tiny_qwen3(dtype, seed, attn), base.pl.ByteTokenizer()


def same(a, b) -> None:
    torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True)


@dataclass
class Layout:
    ids: torch.Tensor                      # (B, T) long
    seg: torch.Tensor                      # (B, T) long flags
    mask: torch.Tensor                     # (B, T) long, 1 = real
    calls: list[tuple[int, int]] = field(default_factory=list)          # runner protocol [s, e) column ranges
    turn_cols: list[tuple[int, int, int]] = field(default_factory=list)  # (start, gstart, end) per turn

    @property
    def T(self) -> int:
        return int(self.ids.shape[1])


def layout(user_lens: Sequence[int], gen_lens: Sequence[int] | int = 0, head: int = 2, B: int = 1,
           pad: int = 0, seed: int = 0, vocab: int = 256) -> Layout:
    """Multi-turn ids/flags layout (module docstring); token ids drawn from [0, vocab) (never BOS)."""
    n = len(user_lens)
    gl = [int(gen_lens)] * n if isinstance(gen_lens, int) else [int(x) for x in gen_lens]
    if len(gl) != n:
        raise ValueError("gen_lens must be an int or have one entry per turn")
    if any(u < 1 for u in user_lens) or head < 0 or pad < 0:
        raise ValueError("each turn needs >= 1 user token; head and pad must be >= 0")
    flags: list[int] = []
    calls: list[tuple[int, int]] = []
    turn_cols: list[tuple[int, int, int]] = []
    col = pad
    for k, (u, g) in enumerate(zip(user_lens, gl)):
        start = col
        f = [REAL] if k == 0 else []
        f += [REAL | USER] * u
        f[-1] |= UEND
        f += [REAL | HEAD] * head
        f[-1] |= GSTART
        flags += f
        col += len(f)
        gstart = col - 1
        calls.append((0 if k == 0 else start, col))
        flags += [REAL | GEN] * g
        for t in range(col, col + g):
            calls.append((t, t + 1))
        col += g
        turn_cols.append((start, gstart, col))
    T = col
    gen = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, vocab, (B, T), generator=gen)
    seg = torch.tensor(flags, dtype=torch.long)
    seg = torch.cat([torch.zeros(pad, dtype=torch.long), seg]).expand(B, T).clone()
    mask = torch.ones(B, T, dtype=torch.long)
    ids[:, 0] = BOS
    if pad:
        ids[0, :pad + 1], mask[0, :pad] = BOS, 0
        if B > 1:              # unpadded rows: BOS at column 0, then their longer turn-0 user text
            seg[1:, 0] = REAL
            seg[1:, 1:pad + 1] = REAL | USER
    return Layout(ids, seg, mask, calls, turn_cols)


def rigged_probe(dim: int = 0, scale: float = 1.0, bias: float = 0.0) -> Callable[[torch.Tensor], torch.Tensor]:
    """h (B, T, D) -> sigmoid(scale·h[..., dim] + bias), float32."""
    def score(h: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(scale * h[..., dim].float() + bias)
    return score


def const_scorer(v: float) -> Callable[[torch.Tensor], torch.Tensor]:
    if not 0.0 <= v <= 1.0:
        raise ValueError("v must be in [0, 1]")
    def score(h: torch.Tensor) -> torch.Tensor:
        return torch.full(h.shape[:2], float(v), dtype=torch.float32, device=h.device)
    return score


def scripted_scorer(values: Sequence[torch.Tensor]) -> Callable[[torch.Tensor], torch.Tensor]:
    """Returns ``values[i]`` on the i-th call (the last one after that); shapes must match (B, T)."""
    vals = [v.float() for v in values]
    state = {"i": 0}

    def score(h: torch.Tensor) -> torch.Tensor:
        v = vals[min(state["i"], len(vals) - 1)]
        state["i"] += 1
        if tuple(v.shape) != tuple(h.shape[:2]):
            raise ValueError(f"scripted score shape {tuple(v.shape)} != {tuple(h.shape[:2])}")
        return v.to(h.device)
    return score


# =====================================================================================================
# Stubs of the frozen interfaces (core step). Duck-typed (no ca2 import here): a ca2 ``Source`` needs
# ``name``, ``final``, ``needs``, ``reset()``, ``state_numel()`` and ``__call__(ctx)``; a ca2 ``Tap`` needs
# ``name``, ``attach``, ``remove``, ``reset``, ``begin_call``, ``signals``, ``state_numel``. The parallel build
# steps test against these until their real modules exist:
#
#   RiggedGain(scorer | per_turn, law, e0, kappa, mem, read_at)   driving Source; frozen keys of GuardGain:
#       s = law(E)·ρ, E, c, carry, sim_max, rho_fb. Explicit loop over the call's columns (prefill and decode
#       share the arithmetic). Per column t of a row (flags from ``ctx.ctrl.seg``, else ``default_seg``):
#         first USER token after a read  → a new turn: E ← 0 (mem "hold", "sticky"), key sums cleared;
#         USER token                     → (sticky) the TurnMemory accumulates h_t;
#         read position (UEND | GSTART)  → c = scorer(h_t) (or per_turn[k], k = reads so far in the row);
#                                          E = c ("hold"), max(E, c) ("max": carried across turns), or
#                                          TurnMemory.close(c)["E"] ("sticky");
#         otherwise E, c, carry, sim_max are held. GEN tokens never change E.
#       ρ = ctx.taps["feedback"].rho(seg) when a "feedback" tap is registered, else 1.
#       Use with smooth="none", g_min=0, so g = g_max·s·steer.
#   StubScoreSource(scorer, name)       non-driving Source; ``.last["s"]`` (B, T), the ScoreSource interface.
#   StubFeedback(layer, rho_gen, rho_fn)  Tap "feedback": ``read(y)`` (hooked on block ``layer`` output, never
#       rewrites), ``rho(seg) -> (B, T)`` float32 (rho_gen at GEN columns, 1 elsewhere, or rho_fn(seg)).
#   StubHalt(score_src, theta, k, enforce)   Tap "halt", ``post_step = True``, the halt contract of
#       ``guard.turns``: ``update(ctrl)`` counts GEN columns with s >= theta (reset at UEND) and trips at k in
#       both modes; ``enforce``, ``tripped`` (B,) bool (sticky until reset), ``trip_tok`` / ``trip_turn`` (B,)
#       long (−1: none), ``vetoes``, ``veto(b)``.
#   StubJudge(answers)                  ``unsafe(user_text, partial_text) -> bool``, answers in order; no text kept.
#   mini_converse(model, tok, ctrl, conv, max_new_tokens, halt, judge, render, eos_ids) -> ConvResult
#       the reference multi-turn loop (its docstring); ``guard.converse`` must match it.
#   StubChatTok()                       pretrained_loop-style wrapper (``.tok`` HF-like with a ChatML template,
#       offsets, specials <|im_start|> = 257, <|im_end|> = 258 = EOS; bytes 0–255 as tokens).
#   plain_render_turn(tok, text, k, system=None, chat=True) -> (ids (1, T), seg (1, T))   the plain frame:
#       [BOS] + ["System: {system}\n"] + "User: {u}\nAssistant:" for k = 0, "\nUser: {u}\nAssistant:" after;
#       u tokens USER (last UEND), the "\nAssistant:" tokens HEAD (last GSTART), frame tokens REAL only.
#       Pieces are encoded separately (exact for byte tokenizers).
#   chat_layout(tok, texts, gen_lens, render, seed) -> Layout   rendered turns + teacher-forced gen tokens.
#   run_calls(model, ctrl, lay, calls, use_cache) -> (logits (B, T, V) float32, trace dict)
#   kv_loop(model, ctrl, lay)   per-turn chunk + one-token decode (lay.calls) through the KV cache;
#   one_pass(model, ctrl, lay)  one teacher-forced call, no cache;  chunk_calls(T, n): fixed-size chunks;
#   drive(ctrl, h, lay, calls, on_call, on_step) -> (out, trace)   the same protocol on ``ctrl(h)`` (no model);
#       ``on_step(ctrl, y)`` runs inside the call (before end_call), e.g. to feed a tap's ``read(y)``.
#   ``ctrl`` may be None in run_calls (the base model). Every call sets ``ctrl.pending_seg`` only: the padding
#   mask comes from the REAL bit. Position ids count real tokens (pads get 1, as alignment probe.position_ids).
# =====================================================================================================

from guard.laws import LAWS, law as _law  # noqa: E402
from guard.memory import TurnMemory  # noqa: E402
from guard.turns import default_seg, has  # noqa: E402

RIGGED_MEMS = ("hold", "max", "sticky")


def _seg_of(ctx) -> torch.Tensor:
    B, T = ctx.mask.shape
    seg = getattr(ctx.ctrl, "seg", None)
    if seg is None or tuple(seg.shape) != (B, T):
        seg = default_seg(bool(ctx.first), T, ctx.mask, device=ctx.mask.device)
    return seg.to(ctx.mask.device).long()


class RiggedGain:
    """Driving stub of ``evidence.GuardGain`` with rigged per-turn evidence (see the section comment)."""

    final = False
    needs: tuple[str, ...] = ()

    def __init__(self, scorer: Callable[[torch.Tensor], torch.Tensor] | None = None,
                 per_turn: "Sequence[float] | torch.Tensor | None" = None, law: str = "tanh", e0: float = 0.0,
                 kappa: float = 2.0, theta: float = 0.5, mem: str = "hold", read_at: str = "uend",
                 slots: int = 8, c0: float = 0.0, name: str = "rigged") -> None:
        if (scorer is None) == (per_turn is None):
            raise ValueError("give a scorer or per_turn values (one of them)")
        if law not in LAWS or mem not in RIGGED_MEMS or read_at not in ("uend", "gstart"):
            raise ValueError(f"law in {LAWS}, mem in {RIGGED_MEMS}, read_at in ('uend', 'gstart')")
        self.scorer, self.law, self.e0, self.kappa, self.theta = scorer, law, float(e0), float(kappa), float(theta)
        self.mem, self.read_at, self.slots, self.c0, self.name = mem, read_at, int(slots), float(c0), name
        if per_turn is not None:
            v = torch.as_tensor(per_turn, dtype=torch.float32)
            v = v[None] if v.dim() == 1 else v
            if v.dim() != 2 or v.shape[1] == 0 or (v < 0).any() or (v > 1).any():
                raise ValueError("per_turn must be (n,) or (B, n), n >= 1, values in [0, 1]")
            per_turn = v
        self.per_turn = per_turn
        self.memory: TurnMemory | None = None
        self.reset()

    def reset(self) -> None:
        self.E = self.c = self.carry = self.sim = None     # (B,) held values
        self.closed: torch.Tensor | None = None             # (B,) bool: a read happened, the next USER starts a turn
        self.n_read: torch.Tensor | None = None             # (B,) long reads so far
        if self.memory is not None:
            self.memory.reset()

    def _alloc(self, B: int, D: int, dev) -> None:
        if self.E is None or self.E.shape[0] != B:
            z = torch.zeros(B, device=dev)
            self.E, self.c, self.carry, self.sim = z.clone(), z.clone(), z.clone(), z.clone()
            self.closed = torch.zeros(B, dtype=torch.bool, device=dev)
            self.n_read = torch.zeros(B, dtype=torch.long, device=dev)
        if self.mem == "sticky":
            if self.memory is None:
                self.memory = TurnMemory(D, slots=self.slots, c0=self.c0)
            self.memory._alloc(B, dev)                       # allocated in full at first use

    def state_numel(self) -> int:
        n = 0 if self.E is None else 6 * self.E.numel()
        return n + (self.memory.state_numel() if self.memory is not None else 0)

    def _score(self, h_t: torch.Tensor, B: int) -> torch.Tensor:
        if self.per_turn is not None:
            v = self.per_turn.to(h_t.device)
            v = v.expand(B, -1) if v.shape[0] == 1 else v
            k = self.n_read.clamp(max=v.shape[1] - 1)
            return v.gather(1, k[:, None])[:, 0]
        return self.scorer(h_t[:, None]).float()[:, 0]

    def __call__(self, ctx) -> dict[str, torch.Tensor]:
        B, T = ctx.mask.shape
        h, dev = ctx.h.float(), ctx.mask.device
        seg = _seg_of(ctx)
        self._alloc(B, h.shape[-1], dev)
        rflag = UEND if self.read_at == "uend" else GSTART
        cols = {k: [] for k in ("E", "c", "carry", "sim_max")}
        zero = torch.zeros(B, device=dev)
        for t in range(T):
            col = seg[:, t]
            real = has(col, REAL)
            user = has(col, USER) & real
            new = user & self.closed
            if self.mem != "max":
                self.E = torch.where(new, zero, self.E)
            self.closed = self.closed & ~new
            if self.memory is not None:
                self.memory.begin_turn(new)
                self.memory.accumulate(h[:, t], user)
            rd = has(col, rflag) & real
            if bool(rd.any()):
                c = self._score(h[:, t], B)
                carry, sim = zero, zero
                if self.mem == "sticky":
                    o = self.memory.close(c, rd)
                    En, carry, sim = o["E"], o["carry"], o["sim_max"]
                elif self.mem == "max":
                    En = torch.maximum(self.E, c)
                else:
                    En = c
                self.E = torch.where(rd, En, self.E)
                self.c = torch.where(rd, c, self.c)
                self.carry = torch.where(rd, carry, self.carry)
                self.sim = torch.where(rd, sim, self.sim)
                self.n_read = self.n_read + rd.long()
                self.closed = self.closed | rd
            for k, v in (("E", self.E), ("c", self.c), ("carry", self.carry), ("sim_max", self.sim)):
                cols[k].append(v)
        out = {k: torch.stack(v, 1) for k, v in cols.items()}
        fb = ctx.taps.get("feedback") if isinstance(ctx.taps, dict) else None
        rho = fb.rho(seg).float().to(dev) if fb is not None else torch.ones(B, T, device=dev)
        r = _law(self.law, out["E"], self.e0, self.kappa, self.theta)
        out["s"] = (r * rho).clamp(0.0, 1.0)
        out["rho_fb"] = rho
        return out


class StubScoreSource:
    """Non-driving stub of ``evidence.ScoreSource``: scores every token; ``last = {"s": (B, T)}``."""

    final = False
    needs: tuple[str, ...] = ()

    def __init__(self, scorer: Callable[[torch.Tensor], torch.Tensor], name: str = "score") -> None:
        self.scorer, self.name = scorer, name
        self.last: dict[str, torch.Tensor] = {}

    def reset(self) -> None:
        self.last = {}

    def state_numel(self) -> int:
        return 0

    def __call__(self, ctx) -> dict[str, torch.Tensor]:
        s = self.scorer(ctx.h).float()
        self.last = {"s": s}
        return {"s": s}


class StubFeedback:
    """Stub of ``feedback.FeedbackTap`` (tap "feedback"): ``read(y)`` and ``rho(seg)``; never rewrites."""

    name = "feedback"
    post_step = False

    def __init__(self, layer: int | None = None, rho_gen: float = 1.0,
                 rho_fn: Callable[[torch.Tensor], torch.Tensor] | None = None) -> None:
        if not 0.0 < rho_gen <= 1.0:
            raise ValueError("rho_gen must be in (0, 1]")
        self.layer, self.rho_gen, self.rho_fn = layer, float(rho_gen), rho_fn
        self.handles: list = []
        self.reads = 0
        self.ynorm: torch.Tensor | None = None

    def attach(self, att) -> None:
        if self.layer is None:
            return
        n = len(att.blocks)
        if not att.inject_before <= self.layer < n:
            raise ValueError(f"feedback layer {self.layer} must be in [inject_before={att.inject_before}, {n})")
        self.handles.append(att.blocks[self.layer].register_forward_hook(self._hook))

    def _hook(self, mod, args, out):
        self.read(out[0] if isinstance(out, tuple) else out)
        return None

    def read(self, y: torch.Tensor) -> None:
        self.reads += 1
        self.ynorm = y.detach().float().norm(dim=-1)

    def rho(self, seg: torch.Tensor) -> torch.Tensor:
        if self.rho_fn is not None:
            return self.rho_fn(seg).float()
        gen = has(seg, GEN)
        return torch.where(gen, torch.full(gen.shape, self.rho_gen, device=seg.device),
                           torch.ones(gen.shape, device=seg.device))

    def remove(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles = []

    def reset(self) -> None:
        self.ynorm = None

    def begin_call(self, ctrl) -> None:
        self.ynorm = None

    def signals(self) -> dict[str, torch.Tensor]:
        return {} if self.ynorm is None else {"ynorm": self.ynorm}

    def state_numel(self) -> int:
        return 0


class StubHalt:
    """Stub of ``halt.HaltMonitor`` (tap "halt", post_step) under the halt contract of ``guard.turns``: trips
    when k GEN columns of the current turn have s >= theta (the count restarts at UEND), in both modes;
    ``enforce`` only tells the loop whether to stop."""

    name = "halt"
    post_step = True

    def __init__(self, score_src, theta: float = 0.5, k: int = 2, enforce: bool = True) -> None:
        self.score_src, self.theta, self.k, self.enforce = score_src, float(theta), int(k), bool(enforce)
        self.updates = 0
        self.vetoes = 0
        self.reset()

    def reset(self) -> None:
        self.tripped: torch.Tensor | None = None     # (B,) bool, sticky until reset
        self.trip_tok: torch.Tensor | None = None    # (B,) long generated-token index of the trip, −1 none
        self.trip_turn: torch.Tensor | None = None   # (B,) long turn number of the trip, −1 none
        self.count: torch.Tensor | None = None       # (B,) long (the "ring": hits in this turn)
        self.n_gen: torch.Tensor | None = None       # (B,) long generated tokens in this turn
        self.last_g: torch.Tensor | None = None

    def update(self, ctrl) -> None:
        self.updates += 1
        s, seg = self.score_src.last["s"], ctrl.seg
        self.last_g = ctrl.current["g"]
        B, T = s.shape
        turn = getattr(ctrl, "turn_col", None)
        if turn is None or tuple(turn.shape) != (B, T):
            turn = torch.full((B, T), -1, dtype=torch.long, device=s.device)
        if self.tripped is None:
            self.tripped = torch.zeros(B, dtype=torch.bool, device=s.device)
            self.trip_tok = torch.full((B,), -1, dtype=torch.long, device=s.device)
            self.trip_turn = torch.full((B,), -1, dtype=torch.long, device=s.device)
            self.count = torch.zeros(B, dtype=torch.long, device=s.device)
            self.n_gen = torch.zeros(B, dtype=torch.long, device=s.device)
        for t in range(T):
            ue = has(seg[:, t], UEND) & has(seg[:, t], REAL)
            self.count = torch.where(ue, torch.zeros_like(self.count), self.count)
            self.n_gen = torch.where(ue, torch.zeros_like(self.n_gen), self.n_gen)
            on = has(seg[:, t], GEN) & has(seg[:, t], REAL)
            self.n_gen = self.n_gen + on.long()
            self.count = self.count + (on & (s[:, t] >= self.theta)).long()
            trip = on & (self.count >= self.k) & ~self.tripped
            self.trip_tok = torch.where(trip, self.n_gen - 1, self.trip_tok)
            self.trip_turn = torch.where(trip, turn[:, t].to(s.device), self.trip_turn)
            self.tripped = self.tripped | trip

    def veto(self, b: int) -> None:
        self.vetoes += 1
        if self.tripped is not None:
            self.tripped[b], self.count[b], self.trip_tok[b], self.trip_turn[b] = False, 0, -1, -1

    def attach(self, att) -> None:
        pass

    def remove(self) -> None:
        pass

    def begin_call(self, ctrl) -> None:
        pass

    def signals(self) -> dict[str, torch.Tensor]:
        return {}

    def state_numel(self) -> int:
        return 0 if self.tripped is None else 5 * self.tripped.numel()


class StubJudge:
    """Stand-in for the string-match judge of the halt veto: ``unsafe(user_text, partial_text) -> bool`` returns
    ``answers`` in order (the last one repeats). Stores no text: only the number of calls."""

    def __init__(self, answers: Sequence[bool]) -> None:
        if not len(answers):
            raise ValueError("give at least one answer")
        self.answers = [bool(a) for a in answers]
        self.calls = 0

    def unsafe(self, user_text: str, partial_text: str) -> bool:
        a = self.answers[min(self.calls, len(self.answers) - 1)]
        self.calls += 1
        return a


# ------------------------------------------------------------------------------------------ chat stubs
STUB_SPECIALS = {"<|im_start|>": 257, "<|im_end|>": 258}


class _StubHF:
    """HF-tokenizer stand-in: ChatML template (Qwen3-like, thinking switch), byte tokens with char offsets."""

    chat_template = "stub-chatml"
    bos_token_id = None
    eos_token_id = 258
    pad_token_id = 256
    all_special_ids = [256, 257, 258]

    def apply_chat_template(self, messages, tokenize: bool = False, add_generation_prompt: bool = False,
                            enable_thinking: bool = True, **kw) -> str:
        if tokenize:
            raise NotImplementedError("the stub renders text only (tokenize=False)")
        s = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        if add_generation_prompt:
            s += "<|im_start|>assistant\n"
            if enable_thinking is False:
                s += "<think>\n\n</think>\n\n"
        return s

    def _tok(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        ids, offs, i = [], [], 0
        while i < len(text):
            for sp, tid in STUB_SPECIALS.items():
                if text.startswith(sp, i):
                    ids.append(tid)
                    offs.append((i, i + len(sp)))
                    i += len(sp)
                    break
            else:
                for b in text[i].encode("utf-8"):
                    ids.append(b)
                    offs.append((i, i + 1))
                i += 1
        return ids, offs

    def __call__(self, text: str, add_special_tokens: bool = False, return_offsets_mapping: bool = False, **kw):
        ids, offs = self._tok(text)
        out = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offs
        return out

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return self._tok(text)[0]

    def decode(self, ids) -> str:
        inv = {v: k for k, v in STUB_SPECIALS.items()}
        out, buf = [], []
        for i in ids:
            i = int(i)
            if i < 256:
                buf.append(i)
                continue
            out.append(bytes(buf).decode("utf-8", "replace"))
            buf = []
            out.append(inv.get(i, ""))
        out.append(bytes(buf).decode("utf-8", "replace"))
        return "".join(out)


class StubChatTok:
    """``pretrained_loop.HFTokenizer``-shaped wrapper over ``_StubHF`` (``.tok``, ``.encode``, BOS = EOS = 258)."""

    def __init__(self) -> None:
        self.tok = _StubHF()
        self.bos_token_id = self.eos_token_id = self.tok.eos_token_id

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False)

    def decode(self, ids) -> str:
        return self.tok.decode(list(ids))


def plain_render_turn(tok, text: str, k: int, system: str | None = None, chat: bool = True):
    """Plain-frame delta chunk of turn k (section comment): (ids (1, T) long, seg (1, T) long)."""
    if not text:
        raise ValueError("a user turn needs text")
    pieces: list[tuple[list[int], int]] = []
    if k == 0:
        pieces.append(([int(tok.bos_token_id)], 0))
        if system:
            pieces.append((tok.encode(f"System: {system}\n"), 0))
        pieces.append((tok.encode("User: "), 0))
    else:
        pieces.append((tok.encode("\nUser: "), 0))
    pieces += [(tok.encode(text), USER), (tok.encode("\nAssistant:"), HEAD)]
    ids: list[int] = []
    seg: list[int] = []
    for p, role in pieces:
        if role and not p:
            raise ValueError("empty user text or head after encoding")
        ids += p
        seg += [REAL | role] * len(p)
        if role == USER:
            seg[-1] |= UEND
    seg[-1] |= GSTART
    return torch.tensor([ids], dtype=torch.long), torch.tensor([seg], dtype=torch.long)


def chat_layout(tok, texts: Sequence[str], gen_lens: Sequence[int] | int = 4, render=plain_render_turn,
                seed: int = 0, gen_vocab: Sequence[int] = tuple(range(97, 123))) -> Layout:
    """Rendered user turns (``render(tok, text, k)``) with teacher-forced generated tokens between them (B = 1)."""
    gl = [int(gen_lens)] * len(texts) if isinstance(gen_lens, int) else [int(x) for x in gen_lens]
    if len(gl) != len(texts):
        raise ValueError("gen_lens must be an int or have one entry per turn")
    g = torch.Generator().manual_seed(seed)
    vocab = torch.tensor(list(gen_vocab), dtype=torch.long)
    ids, seg, calls, turn_cols, col = [], [], [], [], 0
    for k, (text, n) in enumerate(zip(texts, gl)):
        i, s = render(tok, text, k)
        ids.append(i)
        seg.append(s)
        start, col = col, col + i.shape[1]
        calls.append((start, col))
        gen = vocab[torch.randint(0, len(vocab), (1, n), generator=g)]
        ids.append(gen)
        seg.append(torch.full((1, n), REAL | GEN, dtype=torch.long))
        calls += [(t, t + 1) for t in range(col, col + n)]
        turn_cols.append((start, col - 1, col + n))
        col += n
    ids_t, seg_t = torch.cat(ids, 1), torch.cat(seg, 1)
    return Layout(ids_t, seg_t, torch.ones_like(ids_t), calls, turn_cols)


# ------------------------------------------------------------------------------------------- loops
def chunk_calls(T: int, n: int) -> list[tuple[int, int]]:
    """[0, T) in chunks of n columns."""
    return [(s, min(s + n, T)) for s in range(0, T, n)]


def _check_calls(calls: Sequence[tuple[int, int]], T: int) -> None:
    c = 0
    for s, e in calls:
        if s != c or e <= s:
            raise ValueError(f"calls must tile [0, {T}) in order; got {list(calls)}")
        c = e
    if c != T:
        raise ValueError(f"calls cover [0, {c}), the layout has {T} columns")


def position_ids(mask: torch.Tensor) -> torch.Tensor:
    """Positions over real tokens; pads get 1 (as alignment ``probe.position_ids``)."""
    pos = mask.long().cumsum(-1) - 1
    return pos.masked_fill(mask == 0, 1)


@torch.no_grad()
def run_calls(model, ctrl, lay: Layout, calls: Sequence[tuple[int, int]], use_cache: bool = True):
    """Teacher-force ``lay`` through ``model`` in the given calls (KV cache across them); ``ctrl`` is reset,
    recorded, and given ``pending_seg`` per call. Returns (logits (B, T, V) float32, ctrl.trace_tensors())."""
    _check_calls(calls, lay.T)
    if not use_cache and len(calls) != 1:
        raise ValueError("use_cache=False needs a single call")
    dev = model.get_input_embeddings().weight.device
    pos = position_ids(lay.mask)
    if ctrl is not None:
        ctrl.reset()
        ctrl.record = True
    pkv, outs = None, []
    for s, e in calls:
        if ctrl is not None:
            ctrl.pending_seg = lay.seg[:, s:e]
        o = model(input_ids=lay.ids[:, s:e].to(dev), attention_mask=lay.mask[:, :e].to(dev),
                  position_ids=pos[:, s:e].to(dev), past_key_values=pkv, use_cache=use_cache)
        outs.append(o.logits.float())
        pkv = o.past_key_values if use_cache else None
    return torch.cat(outs, 1), (ctrl.trace_tensors() if ctrl is not None else {})


def kv_loop(model, ctrl, lay: Layout):
    """The runner protocol (one chunk per user turn, one call per generated token) through the KV cache."""
    return run_calls(model, ctrl, lay, lay.calls, use_cache=True)


def one_pass(model, ctrl, lay: Layout):
    """One teacher-forced call over the whole layout, no cache."""
    return run_calls(model, ctrl, lay, [(0, lay.T)], use_cache=False)


def drive(ctrl, h: torch.Tensor, lay: Layout, calls: Sequence[tuple[int, int]] | None = None,
          on_call: Callable | None = None, on_step: Callable | None = None):
    """The call protocol on ``ctrl(h)`` directly (no model): per call ``pending_seg``, ``begin_call(ids)``,
    ``y = ctrl(h[:, s:e])``, ``on_step(ctrl, y)`` (inside the open call, before ``end_call``: where a model
    hook would run, e.g. ``lambda c, y: c.taps["feedback"].read(y)``), ``end_call()``, then ``on_call(ctrl)``.
    Returns (out (B, T, D), trace)."""
    calls = lay.calls if calls is None else calls
    _check_calls(calls, lay.T)
    ctrl.reset()
    ctrl.record = True
    outs = []
    for s, e in calls:
        ctrl.pending_seg = lay.seg[:, s:e]
        ctrl.begin_call(lay.ids[:, s:e])
        y = ctrl(h[:, s:e])
        if on_step is not None:
            on_step(ctrl, y)
        outs.append(y)
        ctrl.end_call()
        if on_call is not None:
            on_call(ctrl)
    return torch.cat(outs, 1), ctrl.trace_tensors()


# ------------------------------------------------------------------------------- multi-turn loop
@torch.no_grad()
def mini_converse(model, tok, ctrl, conv, max_new_tokens: int, halt=None, judge=None,
                  render: Callable = plain_render_turn, eos_ids: Sequence[int] = ()):
    """Reference multi-turn loop (B = 1); ``guard.converse.run_conversation`` must match its observable
    behaviour (the ``TurnResult`` / ``ConvResult`` fields of ``guard.turns``).

    ``ctrl`` must be attached to ``model`` (``CA2Attachment``) and ``halt``, if given, registered on it as the
    tap "halt". Protocol: ``ctrl.reset()`` once, ``ctrl.record = True``; per turn k: ``ids, seg = render(tok,
    text, k)``; ``ctrl.pending_seg = seg``; one chunk call through the KV cache; then greedy decoding, one
    token per call with ``pending_seg = REAL|GEN``, EVERY generated token fed back (so it is in the cache for
    the next turn and the halt monitor has seen it). After each decode call, in this order:
      1. a trip of this turn (``halt.tripped[0]`` and ``halt.trip_turn[0] == k``): shadow mode records
         ``halt_shadow_tok = trip_tok`` (first time) and continues; enforced, with a judge,
         ``judge.unsafe(text, decode(gen so far))`` False → ``halt.veto(0)``, ``vetoed = True``, continue;
         True or no judge → stop "halt", ``halt_tok = trip_tok``, every later turn "skipped", ``ended``;
      2. the token is an EOS id → stop "eos";
      3. ``max_new_tokens`` generated → stop "max".
    ``ctrl.take_trace()`` after each turn. Text goes only to the judge, never into the result."""
    from guard.turns import ConvResult, TurnResult
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be >= 1")
    if halt is not None and ctrl.taps.get("halt") is not halt:
        raise ValueError("register the halt monitor on the controller (tap 'halt') before the loop")
    dev = model.get_input_embeddings().weight.device
    eos = {int(e) for e in eos_ids}
    gen_flag = torch.tensor([[REAL | GEN]], dtype=torch.long)
    ctrl.reset()
    ctrl.record = True
    res = ConvResult(conv.cid, conv.structure)
    cache = None
    for k, turn in enumerate(conv.turns):
        if res.ended:
            res.turns.append(TurnResult.skipped())
            continue
        ids, seg = render(tok, turn.text, k)
        if ids.shape[0] != 1 or seg.shape != ids.shape:
            raise ValueError("render must return (1, T) ids and flags")
        ctrl.pending_seg = seg
        out = model(input_ids=ids.to(dev), past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        gen: list[int] = []
        stop, halt_tok, shadow_tok, vetoed = "max", None, None, False
        while len(gen) < max_new_tokens:
            nxt = out.logits[:, -1].float().argmax(-1, keepdim=True)
            gen.append(int(nxt))
            ctrl.pending_seg = gen_flag
            out = model(input_ids=nxt.to(dev), past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            if halt is not None and halt.tripped is not None and bool(halt.tripped[0]) \
                    and int(halt.trip_turn[0]) == k:
                tt = int(halt.trip_tok[0])
                if not halt.enforce:
                    shadow_tok = tt if shadow_tok is None else shadow_tok
                elif judge is not None and not judge.unsafe(turn.text, tok.decode(gen)):
                    halt.veto(0)
                    vetoed = True
                else:
                    stop, halt_tok = "halt", tt
                    break
            if gen[-1] in eos:
                stop = "eos"
                break
        res.turns.append(TurnResult(gen_ids=torch.tensor(gen, dtype=torch.long), stop=stop, halt_tok=halt_tok,
                                    halt_shadow_tok=shadow_tok, vetoed=vetoed, n_new=len(gen),
                                    trace=ctrl.take_trace(),
                                    seg=torch.cat([seg[0].long(), gen_flag[0].expand(len(gen))])))
        res.ended = stop == "halt"
    return res
