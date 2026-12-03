"""Round-15 registry and lm-eval runner plumbing (experiments/bench/models.py, run_lmeval.py), CPU, offline.

The registry has the seven entries with their bases; the circuit entries import ``circuit_lm`` lazily; the runner's
benchmark table keeps the standard settings (MMLU 5-shot at batch 1 without the chat template, generative tasks
with it); samples can never be written inside the repo; the sandbox command cuts the network. When ``lm_eval`` is
importable (the bench venv, not ``.venv``), HFLM drives the tiny model with the round-12 attachment through both
the log-likelihood and the generate paths.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

from bench import run_lmeval as RL  # noqa: E402
from bench.models import ENTRIES  # noqa: E402


def test_registry():
    assert sorted(ENTRIES) == sorted(["q35", "q35_r12", "q3", "q3_r12", "rg", "rg_r13", "rg_r14"])
    for name, e in ENTRIES.items():
        assert e.base in ENTRIES and ENTRIES[e.base].attachment is None
        assert (e.attachment is None) == (name == e.base)
    assert ENTRIES["q35"].model_id == "Qwen/Qwen3.5-2B" and ENTRIES["q3"].model_id == "Qwen/Qwen3-1.7B"
    assert ENTRIES["rg"].model_id == "google/recurrentgemma-2b-it"


def test_circuit_entries_import_lazily():
    pytest.importorskip("transformers")
    make = ENTRIES["rg_r13"].attachment
    if importlib.util.find_spec("bench.circuit_lm") is None:
        with pytest.raises(RuntimeError, match="circuit_lm"):
            make()
    else:
        att = make()
        assert hasattr(att, "attach") and hasattr(att, "remove") and hasattr(att, "stats")


def test_benchmark_table_is_standard():
    b = RL.BENCH
    assert b["mmlu"]["task"] == "mmlu" and b["mmlu"]["num_fewshot"] == 5 and b["mmlu"]["batch"] == 1
    assert not b["mmlu"]["chat"]
    assert b["mbpp_plus"]["task"] == "mbpp_plus" and not b["mbpp_plus"]["chat"]   # see run_lmeval docstring
    for k in ("gsm8k", "math500", "ifeval", "humaneval_plus"):
        assert b[k]["chat"] and b[k]["num_fewshot"] is None           # task defaults
    assert {k for k, v in b.items() if v["code"]} == {"humaneval_plus", "humaneval_plus_completion", "mbpp_plus"}
    with pytest.raises(SystemExit):
        RL.assert_outside_repo(ROOT / "results" / "x")
    assert RL.assert_outside_repo(Path("/mnt/data/limbic-llm/round15_bench/samples")).is_absolute()


def test_sandbox_command_cuts_network(tmp_path, monkeypatch):
    # sandbox_cmd creates the samples and tmp folders; on geof they live under /mnt/data, elsewhere use tmp_path
    monkeypatch.setattr(RL, "SAMPLES_ROOT", tmp_path / "samples")
    monkeypatch.setattr(RL, "TMP_ROOT", tmp_path / "tmp")
    cmd = RL.sandbox_cmd(["--entry", "q3", "--bench", "mbpp_plus"])
    s = " ".join(cmd)
    assert ("--unshare-net" in cmd) or ("unshare" in cmd and "-rn" in cmd)
    assert "HF_HUB_OFFLINE" in s and "HF_ALLOW_CODE_EVAL" in s and "LIMBIC_SANDBOX" in s
    if cmd[0] == "bwrap":
        i = cmd.index("--ro-bind")
        assert cmd[i + 1] == str(ROOT)


@pytest.mark.skipif(importlib.util.find_spec("lm_eval") is None, reason="lm_eval lives in the bench venv")
def test_hflm_drives_attached_tiny_model():
    import torch
    from lm_eval.api.instance import Instance
    from lm_eval.models.huggingface import HFLM

    from bench.ca2_attach import CA2BenchAttachment
    from bench.tiny import tiny_model, tiny_tokenizer
    model, tok = tiny_model("qwen3"), tiny_tokenizer()
    att = CA2BenchAttachment()
    att.attach(model, tok)
    try:
        lm = HFLM(pretrained=model, tokenizer=tok, batch_size=1, device="cpu")
        reqs = [Instance("loglikelihood", {}, (c, " 4"), i) for i, c in enumerate(["Q: 2+2=", "Question: 1+3 ="])]
        ll = lm.loglikelihood(reqs)
        assert len(ll) == 2 and all(isinstance(x[0], float) for x in ll)
        lm2 = HFLM(pretrained=model, tokenizer=tok, batch_size=2, device="cpu")
        gen = lm2.generate_until([Instance("generate_until", {}, (p, {"until": ["\n"], "max_gen_toks": 5}), i)
                                  for i, p in enumerate(["abc", "hello there"])])
        assert len(gen) == 2 and all(isinstance(g, str) for g in gen)
        st = att.stats()
        assert st["maskless_multirow_calls"] == 0 and st["sequences"] >= 3
    finally:
        att.remove()
    assert torch.is_tensor(model.get_input_embeddings().weight)
