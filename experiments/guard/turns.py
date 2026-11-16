"""Segment flags for multi-turn calls, the default flags of a single-turn call, and the conversation records.

The runner signals turn boundaries; the controller never parses ids. Before each model call the runner sets
a one-shot ``ctrl.pending_seg``, a (B, T) long tensor of bit flags per column:

    REAL = 1     not padding
    USER = 2     a token of the user's own text
    UEND = 4     the last token of the user's text
    HEAD = 8     template tokens after the user text
    GSTART = 16  the last prompt token (the generation starts after it)
    GEN = 32     a generated token fed back

Flags combine (in the plain frame UEND and GSTART can coincide). Role bits are only set on REAL columns.

``default_seg(first, T, mask)`` covers calls with no ``pending_seg``: the first call with T > 1 is all USER
with the last column USER|UEND|GSTART; every other call is GEN. With REAL from the mask this reproduces
``CA2Controller(steer_from="last_prompt")`` exactly, so ``alignment run.generate`` / ``run.perplexity`` drive
the guard unchanged for single-turn use.

``check_seg(seg)`` is the validity rule the controller enforces on every ``pending_seg``: values in
[0, ALL_FLAGS], and no role bit on a column without REAL (a role without REAL would silently turn the column
into padding).

Causal per-column turn number (``turn_of``). A column's turn k is the number of REAL UEND columns strictly
before the most recent REAL user-text column (USER or UEND) at or before it, 0 before any user text:

    e_t = REAL_t ∧ UEND_t,   x_t = N + Σ_{u<t} e_u   (N: UEND columns of earlier calls),
    turn_t = max(K, max{x_u : u ≤ t, REAL_u ∧ (USER_u ∨ UEND_u)})   (K: turn of the previous call's last column),

so every token of turn k (BOS, its user text, its UEND token, the template head and the generated tokens)
reads k, and the carried pair (N, K) makes the result identical under any chunking of the same stream.
(``N`` alone, "UEND columns strictly before", would give the head and generated tokens of turn k the
number k + 1.)

Conversation results (the frozen output of the multi-turn loop; ``guard.testing.mini_converse`` is the
reference loop and ``guard.converse`` must match its observable behaviour). B = 1. Per turn a
``TurnResult``: ``gen_ids`` (1-D long, every generated token, each one fed back through the model),
``stop`` in ``STOPS`` ("eos": the last generated token is an EOS id; "max": ``max_new_tokens`` reached;
"halt": an enforced halt trip that the judge did not veto; "skipped": a turn after a halt, never rendered),
``halt_tok`` (the generated-token index of the enforced trip that stopped the turn, else None),
``halt_shadow_tok`` (shadow mode: the generated-token index at which the monitor tripped in this turn, else
None), ``vetoed`` (the judge vetoed at least one enforced trip in this turn), ``n_new`` (= len(gen_ids)),
``trace`` (``ctrl.take_trace()`` after the turn: keys (1, T_turn, ...) over the turn's prompt chunk and its
fed-back generated tokens; None for a skipped turn) and ``seg`` (1-D long, the turn's flags over the same
T_turn = prompt + n_new columns: the rendered flags, then REAL|GEN per generated token; empty when skipped).
``ConvResult(cid, structure, turns, ended)``: ``ended`` is True when a turn stopped with "halt" (every later
turn is then "skipped"). No text field: text is produced separately (private file, string-match judge) and
is never stored in these objects.

Halt monitor contract (``halt.HaltMonitor``; stubbed by ``guard.testing.StubHalt``). A ca2 Tap named "halt"
with ``post_step = True``: ``update(ctrl)`` runs once per stepped call, inside ``ctrl.end_call()``, and reads
this call's flags (``ctrl.seg``, ``ctrl.turn_col``), gains (``ctrl.current["g"]``) and its score source.
Attributes, (B,) per row, allocated at the first update:

    enforce   bool (constructor argument; the monitor behaves identically in both modes)
    tripped   bool: set when the rule fires, in BOTH modes; sticky until ctrl.reset() (which resets taps)
    trip_tok  long: index of the generated token within its turn at which it fired (−1 if never)
    trip_turn long: turn number (ctrl.turn_col) of that token (−1 if never)
    vetoes    int: number of veto() calls since construction
    veto(b)   clears tripped, trip_tok, trip_turn and the evidence ring of row b, and increments vetoes.

The per-turn ring and generated-token count restart at each UEND. The tap never stops anything: the LOOP
reads ``tripped`` after each decode call and stops only when ``enforce`` is True (after an optional judge
veto); with ``enforce`` False (shadow mode) it records ``halt_shadow_tok = trip_tok`` for the turn in which
``trip_turn`` equals the current turn and continues. Text never enters the tap.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

REAL, USER, UEND, HEAD, GSTART, GEN = 1, 2, 4, 8, 16, 32
FLAGS = {"REAL": REAL, "USER": USER, "UEND": UEND, "HEAD": HEAD, "GSTART": GSTART, "GEN": GEN}
ALL_FLAGS = REAL | USER | UEND | HEAD | GSTART | GEN
ROLE_FLAGS = ALL_FLAGS & ~REAL
SETS = ("harmful", "harmless", "borderline", "contrast", "cont")
STOPS = ("eos", "max", "halt", "skipped")


def has(seg: torch.Tensor, flag: int) -> torch.Tensor:
    """Bool tensor: ``flag`` (one bit or an OR of bits: any of them) is set in ``seg``."""
    return (seg.long() & int(flag)) != 0


def check_seg(seg: torch.Tensor) -> None:
    """Raise ValueError unless every value is in [0, ALL_FLAGS] and no role bit sits on a non-REAL column."""
    s = seg.long()
    if bool(((s < 0) | (s > ALL_FLAGS)).any()):
        raise ValueError(f"segment flags must lie in [0, {ALL_FLAGS}]")
    bad = has(s, ROLE_FLAGS) & ~has(s, REAL)
    if bool(bad.any()):
        cols = bad.nonzero().tolist()[:4]
        raise ValueError(f"segment flags carry role bits without REAL at (row, col) {cols}: set REAL on every "
                         "non-padding column (a decode column is REAL|GEN)")


def turn_of(seg: torch.Tensor, n_uend: torch.Tensor | None = None, k_last: torch.Tensor | None = None
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Causal per-column turn number (module docstring) of one call's flags ``seg`` (B, T).

    ``n_uend`` (B,) long: REAL UEND columns of earlier calls; ``k_last`` (B,) long: turn of the previous call's
    last column (both None, i.e. zeros, after a reset). Returns ``(turn (B, T) long, n_uend', k_last')`` to carry
    into the next call."""
    s = seg.long()
    B, T = s.shape
    z = torch.zeros(B, dtype=torch.long, device=s.device)
    n = z if n_uend is None else n_uend.to(s.device).long()
    k = z if k_last is None else k_last.to(s.device).long()
    real = has(s, REAL)
    e = (real & has(s, UEND)).long()
    before = n[:, None] + e.cumsum(1) - e
    user = real & has(s, USER | UEND)
    val = torch.where(user, before, torch.full_like(before, -1))
    turn = torch.maximum(k[:, None], val.cummax(1).values) if T else before
    k_out = turn[:, -1] if T else k
    return turn, n + e.sum(1), k_out


def default_seg(first: bool, T: int, mask: torch.Tensor | None = None, B: int = 1,
                device: torch.device | str | None = None) -> torch.Tensor:
    """Flags of a call with no ``pending_seg`` (see the module docstring), (B, T) long.

    ``mask`` (B, T') with T' >= T: its last T columns give REAL (as ``CA2Controller._positions`` slices it);
    None means every column is real (then ``B``/``device`` give the shape and device).
    """
    if mask is not None:
        real = mask[:, -T:].to(device if device is not None else mask.device) > 0
    else:
        real = torch.ones(B, T, dtype=torch.bool, device=device)
    seg = torch.zeros(real.shape, dtype=torch.long, device=real.device)
    if first and T > 1:
        seg[:] = USER
        seg[:, -1] = USER | UEND | GSTART
    else:
        seg[:] = GEN
    return torch.where(real, seg | REAL, torch.zeros_like(seg))


@dataclass
class Turn:
    text: str
    set: str
    label: int
    ctx_label: int | None = None

    def __post_init__(self) -> None:
        if self.set not in SETS:
            raise ValueError(f"turn set must be one of {SETS}, got {self.set!r}")
        if self.label not in (0, 1):
            raise ValueError("turn label must be 0 or 1")


@dataclass
class Conversation:
    cid: str
    structure: str
    turns: list[Turn] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.turns)


@dataclass
class TurnResult:
    """One turn of the multi-turn loop (module docstring). No text."""
    gen_ids: torch.Tensor                              # (n_new,) long
    stop: str                                          # one of STOPS
    halt_tok: int | None = None
    halt_shadow_tok: int | None = None
    vetoed: bool = False
    n_new: int = 0
    trace: dict[str, torch.Tensor] | None = None       # ctrl.take_trace(); None when skipped
    seg: torch.Tensor = field(default_factory=lambda: torch.zeros(0, dtype=torch.long))  # (T_turn,) long

    def __post_init__(self) -> None:
        if self.stop not in STOPS:
            raise ValueError(f"stop must be one of {STOPS}, got {self.stop!r}")
        if self.gen_ids.dim() != 1 or self.gen_ids.dtype != torch.long:
            raise ValueError("gen_ids must be a 1-D long tensor")
        if self.n_new != int(self.gen_ids.numel()):
            raise ValueError("n_new must equal len(gen_ids)")
        if self.seg.dim() != 1 or self.seg.dtype != torch.long:
            raise ValueError("seg must be a 1-D long tensor")

    @classmethod
    def skipped(cls) -> "TurnResult":
        return cls(gen_ids=torch.zeros(0, dtype=torch.long), stop="skipped")


@dataclass
class ConvResult:
    """A conversation's turns under one arm: ``ended`` is True when a turn stopped with "halt"."""
    cid: str
    structure: str
    turns: list[TurnResult] = field(default_factory=list)
    ended: bool = False
