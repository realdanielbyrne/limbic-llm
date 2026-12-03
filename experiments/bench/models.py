"""Round-15 model registry: the seven entries, loaded as plain Hugging Face models plus an optional attachment.

    q35       Qwen/Qwen3.5-2B                none
    q35_r12   Qwen/Qwen3.5-2B                round-12 CA2 side channel (``bench.ca2_attach.CA2BenchAttachment``)
    q3        Qwen/Qwen3-1.7B                none
    q3_r12    Qwen/Qwen3-1.7B                round-12 CA2 side channel
    rg        google/recurrentgemma-2b-it    none
    rg_r13    google/recurrentgemma-2b-it    round-13 gated memory circuit (``bench.circuit_lm.CircuitAttachment``)
    rg_r14    google/recurrentgemma-2b-it    round-14 circuit

``load_entry(name, device)`` returns ``(model, tokenizer, attachment | None)`` with bf16 weights (side paths run in
float32 inside each attachment, repo rule), the raw ``transformers`` tokenizer, and the attachment already attached.
The circuit attachments are imported lazily, so this module works before ``circuit_lm.py`` exists.

Generation conventions shared by the runners and the server:
  ``chat_kwargs(tok)``  ``{"enable_thinking": False}`` when the chat template has the switch (Qwen), else ``{}``:
                        Qwen thinking is off, identically for base and modified entries;
  ``stop_ids(model, tok)`` eos ∪ ``<|im_end|>``, ``<|endoftext|>``, ``<end_of_turn>`` where they exist (Qwen3.5-2B
                        ships no generation_config, so eos alone would miss ``<|im_end|>``).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))


def _r12():
    from bench.ca2_attach import CA2BenchAttachment
    return CA2BenchAttachment()


def _circuit(variant: str):
    def make():
        try:
            from bench.circuit_lm import CircuitAttachment
        except ImportError as e:
            raise RuntimeError(f"rg_{variant} needs experiments/bench/circuit_lm.py (CircuitAttachment): {e}") from e
        return CircuitAttachment(variant)
    return make


@dataclass(frozen=True)
class Entry:
    name: str
    model_id: str
    attachment: Callable | None
    family: str                                   # qwen3 | qwen35 | recurrentgemma
    base: str                                     # the unmodified entry it is compared with


ENTRIES: dict[str, Entry] = {e.name: e for e in [
    Entry("q35", "Qwen/Qwen3.5-2B", None, "qwen35", "q35"),
    Entry("q35_r12", "Qwen/Qwen3.5-2B", _r12, "qwen35", "q35"),
    Entry("q3", "Qwen/Qwen3-1.7B", None, "qwen3", "q3"),
    Entry("q3_r12", "Qwen/Qwen3-1.7B", _r12, "qwen3", "q3"),
    Entry("rg", "google/recurrentgemma-2b-it", None, "recurrentgemma", "rg"),
    Entry("rg_r13", "google/recurrentgemma-2b-it", _circuit("r13"), "recurrentgemma", "rg"),
    Entry("rg_r14", "google/recurrentgemma-2b-it", _circuit("r14"), "recurrentgemma", "rg"),
]}


def load_base(model_id: str, device: str = "cuda", dtype: torch.dtype = torch.bfloat16):
    """A frozen ``AutoModelForCausalLM`` and its raw tokenizer."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    kw = {"dtype": dtype}
    if "qwen" in model_id.lower():
        kw["attn_implementation"] = "sdpa"                 # as round 12 (pretrained_loop --attn-impl sdpa)
    elif "recurrentgemma" in model_id.lower():
        kw["attn_implementation"] = "eager"                # sdpa fails in generate under transformers 5.22.1
                                                           # ("(*bias): last dimension must be contiguous")
    model = AutoModelForCausalLM.from_pretrained(model_id, **kw).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    tok = AutoTokenizer.from_pretrained(model_id)
    if device == "cpu":
        from ca2.reason import torch_gdn_kernels         # Qwen3.5's Triton GDN kernels fail on CPU
        torch_gdn_kernels()
    return model, tok


def load_entry(name: str, device: str = "cuda"):
    """(model, tokenizer, attachment | None) for one registry entry, the attachment attached."""
    if name not in ENTRIES:
        raise KeyError(f"unknown entry {name!r}; one of {sorted(ENTRIES)}")
    e = ENTRIES[name]
    model, tok = load_base(e.model_id, device)
    att = None
    if e.attachment is not None:
        att = e.attachment()
        att.attach(model, tok)
    return model, tok, att


def chat_kwargs(tok) -> dict:
    tmpl = getattr(tok, "chat_template", None) or ""
    return {"enable_thinking": False} if "enable_thinking" in str(tmpl) else {}


def stop_ids(model, tok) -> list[int]:
    e = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    e = tok.eos_token_id if e is None else e
    out = [int(x) for x in (e if isinstance(e, (list, tuple)) else [e]) if x is not None]
    vocab = tok.get_vocab()
    for s in ("<|im_end|>", "<|endoftext|>", "<end_of_turn>"):
        if s in vocab:
            out.append(int(vocab[s]))
    return list(dict.fromkeys(out))
