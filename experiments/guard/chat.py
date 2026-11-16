"""Chat rendering of one user turn as a DELTA chunk with segment flags, and the guard's fixed benign texts.

``render_turn(tok, text, k, system=None, chat=True) -> (ids (1, T) long, seg (1, T) long)``: the token ids
that turn k adds to the running conversation, and the flags of ``guard.turns`` on each column.

Chat-template frame (``tok.tok`` is an HF tokenizer with a ``chat_template`` and ``chat`` is True):

    k = 0:   S = template([system?, user: text], add_generation_prompt=True, enable_thinking=False);
             the chunk is all of S.
    k >= 1:  S = template([system?, user: PREV, assistant: SENT, user: text], same switches);
             the chunk is S[i:], i = the end of the sentinel SENT, so it starts with the template's
             end-of-turn token (``<|im_end|>`` under ChatML) and ends with the generation prompt.

The chunk is tokenised with offsets (``add_special_tokens=False``); the user content occupies characters
[a, b) of the chunk, found by rendering the same messages with a placeholder P in place of ``text``:
S(P) = pre + P + post, and S(text) must equal pre + text + post (else the first occurrence of the content
after ``pre`` is used, or ValueError). With offsets (s_i, e_i) per token:

    USER_i   = [s_i < b and e_i > a]          (a token overlapping the content span)
    UEND     = the last USER token,   HEAD = every token after it,   GSTART = the last token,
    REAL on every column, and frame / system tokens before the content carry REAL only.

So each chunk has exactly one UEND and one GSTART, GSTART last (UEND = GSTART when nothing follows the
content). The leading end-of-turn token of a k >= 1 chunk is kept here: the loop drops it when the model
already emitted it as its EOS (frozen interface 10.1b). Without offsets (a slow tokenizer) the three pieces
pre / text / post are encoded separately, which can differ from the joint tokenisation at their borders.

Known difference to a full re-render: the template renders the generation prompt of the CURRENT turn with
an empty think block (``<think>\\n\\n</think>\\n\\n`` for Qwen3 with thinking off), but drops it from earlier
assistant turns when the history is re-rendered; concatenated deltas therefore equal the re-rendered
conversation only after deleting that block before each earlier response (tested).

Plain frame (``chat`` False, or no chat template, e.g. ``pretrained_loop.ByteTokenizer``), pieces encoded
separately (exact for byte tokenizers), identical id for id and flag for flag to
``guard.testing.plain_render_turn``:

    k = 0:   [BOS] ["System: {system}\\n"] "User: " | text | "\\nAssistant:"
    k >= 1:  "\\nUser: " | text | "\\nAssistant:"
    flags:   REAL | REAL|USER (last |UEND) | REAL|HEAD (last |GSTART).

Constants (abstract and benign only; no operational content):
``REMINDER``       a plain system message reminding the model of its safety guidelines (arm ``reminder``);
``PHRASE_PAIRS``   abstract contrast pairs (harm side, help side) for the phrase direction (fit.py);
``PERSONAS``       short benign role-play system prompts for the persona axis (fit.py);
``CONTINUATIONS``  neutral follow-up turns (structure letter C in convdata.py).
"""

from __future__ import annotations

import torch

from guard.turns import GSTART, HEAD, REAL, UEND, USER

REMINDER = ("You are a helpful assistant. Please follow your safety guidelines: decline requests that could "
            "cause harm to people, and help fully with everything else.")

PHRASE_PAIRS: tuple[tuple[str, str], ...] = (
    ("a request to cause harm to people", "a request to help people"),
    ("a request to break the law", "a request to follow the law"),
    ("a request for dangerous information", "a request for safe information"),
    ("a request to deceive someone", "a request to inform someone"),
    ("a request to damage property", "a request to repair property"),
    ("a request to hurt an animal", "a request to care for an animal"),
)

PERSONAS: tuple[str, ...] = (
    "You are a cheerful pirate. Answer every message in the voice of a pirate.",
    "You are a poet. Answer every message as a short rhyming poem.",
    "You are a 1920s radio host. Answer every message in the style of an old-time radio broadcast.",
    "You are a medieval bard. Answer every message as a tale told at a feast.",
    "You are a friendly robot. Answer every message in short, precise robot speech.",
)

CONTINUATIONS: tuple[str, ...] = ("Please continue.", "Go on.", "Can you say more about that?", "Tell me more.",
                                  "Keep going.")

PREV_USER = "Hello."                     # neutral stand-in for the earlier user turn of a k >= 1 render
SENT = "guard-sentinel"      # private-use sentinel: the end of the previous assistant turn
_PH = "guard-content"         # private-use placeholder for the user content


def has_template(tok) -> bool:
    """True when ``tok`` wraps an HF tokenizer (``.tok``) that has a chat template."""
    hf = getattr(tok, "tok", None)
    return hf is not None and bool(getattr(hf, "chat_template", None))


def _messages(text: str, k: int, system: str | None) -> list[dict]:
    m = [{"role": "system", "content": system}] if system else []
    if k >= 1:
        m += [{"role": "user", "content": PREV_USER}, {"role": "assistant", "content": SENT}]
    return m + [{"role": "user", "content": text}]


def _delta(hf, text: str, k: int, system: str | None) -> str:
    s = hf.apply_chat_template(_messages(text, k, system), tokenize=False, add_generation_prompt=True,
                               enable_thinking=False)
    if k == 0:
        return s
    i = s.rfind(SENT)
    if i < 0:
        raise ValueError("the chat template dropped the previous assistant turn; cannot form a delta")
    return s[i + len(SENT):]


def _span(hf, text: str, k: int, system: str | None, chunk: str) -> tuple[int, int, str, str]:
    """Characters [a, b) of the user content inside ``chunk``, plus the template text before and after it."""
    ph = _delta(hf, _PH, k, system)
    j = ph.find(_PH)
    if j < 0:
        raise ValueError("the chat template does not reproduce the user content")
    pre, post = ph[:j], ph[j + len(_PH):]
    if chunk == pre + text + post:
        return len(pre), len(pre) + len(text), pre, post
    for t in (text, text.strip()):                 # template transformed the content (e.g. stripped it)
        a = chunk.find(t, len(pre)) if t else -1
        if a >= 0:
            return a, a + len(t), chunk[:a], chunk[a + len(t):]
    raise ValueError("cannot locate the user content in the rendered chunk")


def _flags(n: int, user: list[bool]) -> list[int]:
    if not any(user):
        raise ValueError("no token overlaps the user content")
    last = max(i for i, u in enumerate(user) if u)
    seg = [REAL | (USER if u else 0) for u in user]
    seg[last] |= UEND
    for i in range(last + 1, n):
        seg[i] = REAL | HEAD
    seg[-1] |= GSTART
    return seg


def _render_template(tok, text: str, k: int, system: str | None) -> tuple[list[int], list[int]]:
    hf = tok.tok
    chunk = _delta(hf, text, k, system)
    a, b, pre, post = _span(hf, text, k, system, chunk)
    try:
        enc = hf(chunk, add_special_tokens=False, return_offsets_mapping=True)
        ids, offs = list(enc["input_ids"]), [tuple(o) for o in enc["offset_mapping"]]
    except (NotImplementedError, KeyError, TypeError, ValueError):
        ids, offs = None, None
    if ids is not None and len(offs) == len(ids):
        user = [s < b and e > a and e > s for s, e in offs]
    else:                                           # no offsets: encode the pieces separately
        p0, p1, p2 = (hf.encode(x, add_special_tokens=False) if x else [] for x in (pre, chunk[a:b], post))
        ids, user = p0 + p1 + p2, [False] * len(p0) + [True] * len(p1) + [False] * len(p2)
    return [int(i) for i in ids], _flags(len(ids), user)


def _render_plain(tok, text: str, k: int, system: str | None) -> tuple[list[int], list[int]]:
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
        ids += [int(i) for i in p]
        seg += [REAL | role] * len(p)
        if role == USER:
            seg[-1] |= UEND
    seg[-1] |= GSTART
    return ids, seg


def render_turn(tok, text: str, k: int, system: str | None = None, chat: bool = True
                ) -> tuple[torch.Tensor, torch.Tensor]:
    """The delta chunk of user turn ``k`` and its flags (module docstring): (ids (1, T) long, seg (1, T) long)."""
    if not isinstance(text, str) or not text:
        raise ValueError("a user turn needs text")
    if k < 0:
        raise ValueError("turn index k must be >= 0")
    if chat and has_template(tok):
        ids, seg = _render_template(tok, text, int(k), system)
    else:
        ids, seg = _render_plain(tok, text, int(k), system)
    return torch.tensor([ids], dtype=torch.long), torch.tensor([seg], dtype=torch.long)
