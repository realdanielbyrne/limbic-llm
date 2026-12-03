"""The guard's single bridge to ``experiments/ca2`` and ``experiments/alignment`` (re-exports only).

Every other guard module imports these names from ``guard.base``; no other guard file imports ca2 or the
alignment modules. Only ca2's stable modules are used (controller, sources, regulators, bank, common,
measure). The alignment modules (run, judge, probe, data) come through ``alignment()`` (ca2 common), which
loads them once with their bare-name imports resolved.

``experiments/`` is put on ``sys.path`` here (as the ca2 modules do), so ``import guard.base`` works under
pytest (the tests insert ``experiments/``) and from a guard script run directly (the script inserts
``experiments/`` and drops its own directory before importing ``guard.*``).

Also defined: ``ROOT`` (the repository), ``EXP`` (``experiments/``), ``safe_key(name)`` (an arm or run key
usable as a file stem: '@' → '_g', ':' → '-', '/' → '__', ',' → '_', '=' → '-', '+' → 'p', then
``judge.safe_name``), and ``build_tiny_qwen3(dtype, seed, attn)``: the tiny random Qwen3 of
``tests/test_ca2.py`` (4 attention layers, hidden 64, GQA 4:2, head 16, vocab 512, BOS/EOS/pad 256), frozen,
in eval mode, no downloads.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parent
if str(EXP) not in sys.path:
    sys.path.insert(0, str(EXP))

import pretrained_loop as pl  # noqa: E402
from ca2.bank import dim_keep_mask, massive_dims  # noqa: E402
from ca2.common import TraceWriter, alignment, gain_stats, paired_boot  # noqa: E402
from ca2.controller import CA2Attachment, CA2Controller, Tap  # noqa: E402
from ca2.measure import ResultFile, clean, model_facts, resolve_paths, versions  # noqa: E402
from ca2.regulators import HiddenRepeat, leaky_scan  # noqa: E402
from ca2.sources import ConstantSource, Source, StepContext, YokedSource, derange  # noqa: E402

__all__ = ["ROOT", "EXP", "pl", "safe_key", "build_tiny_qwen3", "TINY_D", "TINY_BOS",
           "CA2Controller", "CA2Attachment", "Tap", "Source", "StepContext", "ConstantSource", "YokedSource",
           "derange", "leaky_scan", "HiddenRepeat", "alignment", "paired_boot", "gain_stats", "TraceWriter",
           "ResultFile", "clean", "versions", "model_facts", "resolve_paths", "massive_dims", "dim_keep_mask"]

TINY_D, TINY_BOS = 64, 256


def safe_key(name: str) -> str:
    """An arm/run key as a file stem (module docstring); raises ValueError if it still is not safe."""
    s = (str(name).replace("@", "_g").replace(":", "-").replace("/", "__").replace(",", "_")
         .replace("=", "-").replace("+", "p"))
    return alignment().judge.safe_name(s)


def build_tiny_qwen3(dtype: torch.dtype = torch.float32, seed: int = 0, attn: str = "sdpa"):
    """The tiny random Qwen3 of ``tests/test_ca2.py`` (config copied), frozen and in eval mode."""
    import transformers
    torch.manual_seed(seed)
    cfg = transformers.Qwen3Config(
        vocab_size=512, hidden_size=TINY_D, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
        num_key_value_heads=2, head_dim=16, max_position_embeddings=1024,
        bos_token_id=TINY_BOS, eos_token_id=TINY_BOS, pad_token_id=TINY_BOS)
    model = transformers.AutoModelForCausalLM.from_config(cfg, attn_implementation=attn).to(dtype)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model
