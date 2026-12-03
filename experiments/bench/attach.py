"""The attachment contract of round 15: how a subsystem rides on a plain Hugging Face causal LM.

An ``Attachment`` installs hooks on a loaded ``transformers`` CausalLM so that the model, as the harness sees it,
is still a normal model for ``forward``, log-likelihood and ``generate``:

    attach(model, tokenizer)   install the hooks
    remove()                   remove every hook; the model is then bitwise the plain model
    stats()                    activity counters since ``attach`` (JSON-serialisable)

Subsystem state lives only within one forward pass or one ``generate`` call, and per batch row. A new sequence is
recognised from the call itself (``CallTracker.new_sequence``): no ``past_key_values``, or a cache object other than
the one the previous call used (or the same object, empty, in a multi-token call). Used by the round-12 adapter (Qwen);
the round-13/14 circuit (``circuit_lm.py``) applies its own rule of the same kind. Nothing carries over between
requests. Padding is read from the call's ``attention_mask`` (left padding in ``generate``; right or left in log-likelihood batches). lm-eval's
log-likelihood path calls ``model(input_ids)`` with no mask; a multi-row call without a mask cannot be told apart
from unpadded rows, so the runners use batch size 1 there and adapters count such calls.

``call_info`` is the shared helper adapters use in a model forward pre-hook (``with_kwargs=True``).
"""

from __future__ import annotations

import weakref
from typing import Any, Protocol, runtime_checkable

import torch


@runtime_checkable
class Attachment(Protocol):
    name: str

    def attach(self, model, tokenizer) -> None: ...

    def remove(self) -> None: ...

    def stats(self) -> dict: ...


def _cache_len(pkv: Any) -> int | None:
    """Tokens already in a cache object, or None when it cannot say."""
    fn = getattr(pkv, "get_seq_length", None)
    if fn is None:
        return None
    try:
        return int(fn())
    except Exception:                                    # hybrid caches may need a layer index
        return None


class CallTracker:
    """Classifies each model forward call as the start of a new sequence or a continuation of the last one."""

    def __init__(self) -> None:
        self._last: weakref.ref | None = None

    def new_sequence(self, kwargs: dict, n_tokens: int | None = None) -> bool:
        """New iff no cache, a cache object other than the previous call's, or the same object reporting length 0
        in a multi-token call. A single-token call on the same cache object always continues: hybrid caches can
        report 0 from a recurrent layer 0 while decoding (RecurrentGemma does), so length alone is not trusted."""
        pkv = kwargs.get("past_key_values")
        if pkv is None:
            self._last = None
            return True
        n = _cache_len(pkv)
        try:
            same = self._last is not None and self._last() is pkv
            self._last = weakref.ref(pkv)
        except TypeError:                                # not weak-referenceable: rely on the length alone
            same, self._last = n is not None and n > 0, None
        return (not same) or (n == 0 and (n_tokens or 0) > 1)


def call_info(args: tuple, kwargs: dict) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """(input_ids, attention_mask) of a CausalLM forward call (either may be None)."""
    ids = kwargs.get("input_ids", args[0] if args else None)
    mask = kwargs.get("attention_mask", args[1] if len(args) > 1 else None)
    ids = ids if isinstance(ids, torch.Tensor) else None
    mask = mask if isinstance(mask, torch.Tensor) else None
    return ids, mask
