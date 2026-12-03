"""Round 15: standard public benchmarks on the round 12–14 models, run as on any Hugging Face model.

Modules (import as ``from bench.models import ...`` with ``experiments/`` on ``sys.path``):

  attach.py      the ``Attachment`` protocol (attach / remove / stats) and the per-call helpers
  ca2_attach.py  round-12 CA2 side channel as an ``Attachment`` (stage-1 law:agree:reinforce)
  circuit_lm.py  round-13/14 gated memory circuit attachments for RecurrentGemma (built separately)
  models.py      the seven entries and ``load_entry``
  run_lmeval.py  lm-eval runner (MMLU, GSM8K, MATH-500, IFEval, HumanEval+, MBPP+), code tasks sandboxed
  serve.py       OpenAI-compatible HTTP server for one entry (stdlib)
  run_bfcl.py    BFCL runner: serve.py + bfcl generate / evaluate from its own venv

The harnesses live in their own virtual environments (``~/limbic-data/venvs/bench`` and ``.../bfcl``), not in
``.venv``. Generated text goes only to ``/mnt/data/limbic-llm/round15_bench/``.
"""
