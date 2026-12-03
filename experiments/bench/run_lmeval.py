"""Round-15 lm-eval runner: one entry × one benchmark, with lm-eval's standard tasks and default settings.

Run it with the bench venv (``~/limbic-data/venvs/bench/bin/python``), never ``.venv``. The model is loaded by
``bench.models.load_entry`` (bf16, attachment attached) and handed to lm-eval as an in-memory model:
``lm_eval.models.huggingface.HFLM(pretrained=model, tokenizer=tok, batch_size=...)``. The harness is not modified.

Benchmarks (``--bench``) and the lm-eval 0.4.13 tasks used:
  mmlu             ``mmlu``, 5-shot, log-likelihood, no chat template (standard 5-shot MMLU). Batch size 1 for every
                   entry: HFLM's log-likelihood path calls ``model(input_ids)`` without an attention mask, so a
                   multi-row batch hides each row's last real token from an attachment (see ``bench/attach.py``)
  gsm8k            ``gsm8k``, 5-shot (task default), chat template, few-shot as multi-turn
  math500          ``minerva_math500`` (MATH-500 test set, Minerva prompt, 4-shot task default, exact_match and
                   math_verify), chat template, few-shot as multi-turn
  ifeval           ``ifeval``, 0-shot, chat template
  humaneval_plus   ``humaneval_plus_instruct``: lm-eval's ``humaneval_instruct`` (its chat-model HumanEval variant:
                   instruction + gen_prefix, code extracted up to the closing fence) on ``evalplus/humanevalplus``
                   (HumanEval+ tests). lm-eval 0.4.13 ships ``humaneval_plus`` only in the completion format and no
                   instruct variant; the derived config is two keys over the shipped YAML, exactly as lm-eval's own
                   ``humaneval_plus.yaml`` and ``mbpp_plus_instruct.yaml`` are derived. It is written at run time
                   outside the repo. Chat template on
  humaneval_plus_completion  ``humaneval_plus`` as shipped (completion format), chat template off; a reference
  mbpp_plus        ``mbpp_plus`` as shipped (MBPP+ tests, 3-shot ``[BEGIN]``/``[DONE]`` completion format), chat
                   template OFF. In lm-eval 0.4.13 MBPP+ cannot be scored under the chat template: (a) the chat
                   variant ``mbpp_plus_instruct``'s code extractor (``mbpp/utils.py`` ``extract_code_blocks``) prepends
                   a fence to the reply and its optional language-tag group then eats the first word of the code
                   (``def``/``import``), so every solution fails (pass@1 0.00 on the Qwen3-1.7B smoke); (b) plain
                   ``mbpp_plus`` has no extraction filter, and under the chat template the models fence their code
                   in markdown, which fails to parse (0.00 on every Qwen smoke). Without the template the same task
                   scores 0.65 on the Qwen3-1.7B smoke. The same setting for every entry
Chat template on for every generative task except MBPP+ (above) and the ``humaneval_plus_completion`` reference.
Batch sizes: MMLU 1 everywhere; generative tasks 32 for the Qwen entries (the same for base and modified, and
lm-eval sorts requests by length, so batches are composed identically) and 1 for RecurrentGemma entries, whose
unmodified batched generate already differs from batch 1 (``BATCH1_FAMILIES``).
Qwen thinking is off through the chat template (HFLM ``enable_thinking=False``), the same for base and modified
entries; RecurrentGemma's template has no switch.

Code tasks run in a sandbox with no network: the runner re-executes itself under ``bwrap --unshare-net`` (fallback
``unshare -rn``), with the repo read-only except ``results/evolve/round15``, ``HF_HUB_OFFLINE``,
``HF_DATASETS_OFFLINE``, ``HF_EVALUATE_OFFLINE``, ``HF_ALLOW_CODE_EVAL=1`` and ``TMPDIR`` outside the repo.
Every other run is offline too (``--online`` to lift it). ``--prefetch`` (network on, no model) downloads every
task's dataset, the ``code_eval`` metric and the nltk data IFEval needs; run it once first.

Outputs (``--limit`` runs go under ``smoke/``):
  results/evolve/round15/[smoke/]<entry>/<bench>.json       lm-eval's results (``samples`` removed)
  results/evolve/round15/[smoke/]<entry>/<bench>.meta.json  versions, git, command, wall time, items, s/item, peak GPU
                                                            memory, batch size, chat settings, attachment stats
  results/evolve/round15/<entry>/r12_settings.json          resolved round-12 settings (r12 entries)
  /mnt/data/limbic-llm/round15_bench/samples/[smoke/]<entry>/<bench>.jsonl   lm-eval's logged samples (generated
                                                            text: never in the repo)
Capture the console with ``2>&1 | tee results/evolve/round15/<entry>/<bench>.log``.

Usage
  B=~/limbic-data/venvs/bench/bin/python
  $B experiments/bench/run_lmeval.py --prefetch
  CUDA_VISIBLE_DEVICES=1 $B experiments/bench/run_lmeval.py --entry q3 --bench gsm8k --batch-size 32 \\
      2>&1 | tee results/evolve/round15/q3/gsm8k.log
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parent
sys.path.insert(0, str(EXP))

OUT_ROOT = ROOT / "results" / "evolve" / "round15"
DATA_ROOT = Path("/mnt/data/limbic-llm/round15_bench")
SAMPLES_ROOT = DATA_ROOT / "samples"
TMP_ROOT = DATA_ROOT / "tmp"
TASK_DIR = DATA_ROOT / "tasks"

BENCH = {
    "mmlu": dict(task="mmlu", num_fewshot=5, chat=False, code=False, batch=1, n_full=14042),
    "gsm8k": dict(task="gsm8k", num_fewshot=None, chat=True, code=False, batch=32, n_full=1319),
    "math500": dict(task="minerva_math500", num_fewshot=None, chat=True, code=False, batch=32, n_full=500),
    "ifeval": dict(task="ifeval", num_fewshot=None, chat=True, code=False, batch=32, n_full=541),
    "humaneval_plus": dict(task="humaneval_plus_instruct", num_fewshot=None, chat=True, code=True, batch=32,
                           n_full=164),
    "humaneval_plus_completion": dict(task="humaneval_plus", num_fewshot=None, chat=False, code=True, batch=32,
                                      n_full=164),
    "mbpp_plus": dict(task="mbpp_plus", num_fewshot=None, chat=False, code=True, batch=32, n_full=378),
}
OFFLINE = {"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "HF_EVALUATE_OFFLINE": "1"}
# RecurrentGemma's left-padded batched generate is wrong even unmodified under transformers 5.22.1: the decode-step
# padding mask is built with one key column, so a padded row's decode steps attend to nothing (logit errors ~1.0
# from the second generated token; found by the circuit agent). Greedy outputs differ from batch 1 within the first
# few tokens at every batch size tried (2-16). Batch 1 for every rg* generative task.
BATCH1_FAMILIES = ("recurrentgemma",)


# ----------------------------------------------------------------------------------------------- helpers
def assert_outside_repo(p: Path) -> Path:
    p = Path(p).expanduser().resolve()
    if p == ROOT or ROOT in p.parents:
        raise SystemExit(f"{p} lies inside the repository; generated text must stay outside it")
    return p


def derived_tasks() -> Path:
    """Write the derived task configs (outside the repo) and return their directory."""
    import lm_eval
    base = Path(lm_eval.__file__).resolve().parent / "tasks" / "humaneval" / "humaneval_instruct.yaml"
    TASK_DIR.mkdir(parents=True, exist_ok=True)
    text = (f"# humaneval_instruct (lm-eval {lm_eval.__version__}) on the HumanEval+ dataset; written by "
            f"experiments/bench/run_lmeval.py\ninclude: {base}\ntask: humaneval_plus_instruct\n"
            f"dataset_path: evalplus/humanevalplus\n")
    f = TASK_DIR / "humaneval_plus_instruct.yaml"
    if not f.exists() or f.read_text() != text:
        f.write_text(text)
    return TASK_DIR


def task_manager():
    from lm_eval.tasks import TaskManager
    return TaskManager(include_path=str(derived_tasks()))


def git_state() -> dict:
    def run(*a):
        try:
            return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True, timeout=30).stdout
        except Exception:
            return ""
    return {"commit": run("rev-parse", "HEAD").strip(), "branch": run("rev-parse", "--abbrev-ref", "HEAD").strip(),
            "dirty": bool(run("status", "--porcelain", "--untracked-files=no").strip())}


def versions() -> dict:
    import importlib.metadata as md
    out = {"python": platform.python_version()}
    for p in ("lm_eval", "transformers", "torch", "datasets", "fla-core", "flash-linear-attention", "accelerate",
              "evaluate", "math-verify"):
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            out[p] = None
    return out


def _ser(o):
    from lm_eval.utils import handle_non_serializable
    return handle_non_serializable(o)


def n_items(res: dict) -> int:
    ns = res.get("n-samples", {})
    return int(sum(v.get("effective", 0) for v in ns.values()))


def headline(res: dict, task: str) -> dict:
    r = res.get("results", {}).get(task) or {}
    return {k: v for k, v in r.items() if isinstance(v, (int, float)) and k != "alias"}


# ----------------------------------------------------------------------------------------------- sandbox
def sandbox_cmd(argv: list[str]) -> list[str]:
    """The command that re-runs this script with no network (bwrap, else unshare -rn)."""
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    for d in (SAMPLES_ROOT, TMP_ROOT):
        d.mkdir(parents=True, exist_ok=True)
    env = {**OFFLINE, "HF_ALLOW_CODE_EVAL": "1", "TMPDIR": str(TMP_ROOT), "PYTHONDONTWRITEBYTECODE": "1",
           "LIMBIC_SANDBOX": "1"}
    inner = [sys.executable, str(Path(__file__).resolve()), *argv]
    if shutil.which("bwrap") and subprocess.run(["bwrap", "--dev-bind", "/", "/", "--unshare-net", "true"],
                                                capture_output=True).returncode == 0:
        cmd = ["bwrap", "--dev-bind", "/", "/", "--unshare-net", "--die-with-parent",
               "--ro-bind", str(ROOT), str(ROOT), "--bind", str(OUT_ROOT), str(OUT_ROOT)]
        for k, v in env.items():
            cmd += ["--setenv", k, v]
        return cmd + ["--", *inner]
    return ["env", *[f"{k}={v}" for k, v in env.items()], "unshare", "-rn", *inner]


def network_down() -> bool:
    import socket
    try:
        socket.create_connection(("1.1.1.1", 53), timeout=2).close()
        return False
    except OSError:
        return True


# ----------------------------------------------------------------------------------------------- prefetch
def prefetch() -> None:
    """Download every task's data, the code_eval metric and IFEval's nltk data (network on, no model)."""
    from lm_eval.tasks import get_task_dict
    os.environ["HF_ALLOW_CODE_EVAL"] = "1"               # the code tasks' utils run a trivial self-test at import
    tm = task_manager()
    for key, spec in BENCH.items():
        t0 = time.time()
        get_task_dict([spec["task"]], tm)
        print(f"[prefetch] {key} ({spec['task']}) ready in {time.time() - t0:.0f}s", flush=True)
    import evaluate
    os.environ["HF_ALLOW_CODE_EVAL"] = "1"
    evaluate.load("code_eval")
    import nltk
    for pkg in ("punkt", "punkt_tab"):
        nltk.download(pkg, quiet=True)
    print("[prefetch] code_eval metric and nltk data ready", flush=True)


# ----------------------------------------------------------------------------------------------- run
def run(args) -> dict:
    import torch
    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM

    from bench.models import ENTRIES, chat_kwargs, load_entry

    spec = BENCH[args.bench]
    smoke = args.limit is not None
    out_dir = OUT_ROOT / ("smoke" if smoke else "") / args.entry
    smp_dir = assert_outside_repo(Path(args.samples_dir) / ("smoke" if smoke else "") / args.entry)
    out_dir.mkdir(parents=True, exist_ok=True)
    smp_dir.mkdir(parents=True, exist_ok=True)
    family = ENTRIES[args.entry].family
    bs = args.batch_size or (1 if family in BATCH1_FAMILIES else spec["batch"])
    if args.bench == "mmlu" and bs != 1:
        raise SystemExit("mmlu runs at batch size 1 for every entry (log-likelihood calls carry no mask)")
    dev = args.device
    t_load = time.time()
    model, tok, att = load_entry(args.entry, dev)
    t_load = time.time() - t_load
    ck = chat_kwargs(tok)
    lm = HFLM(pretrained=model, tokenizer=tok, batch_size=bs,
              enable_thinking=False if "enable_thinking" in ck else None)
    if att is not None and hasattr(att, "settings") and args.entry.endswith("_r12"):
        (OUT_ROOT / args.entry).mkdir(parents=True, exist_ok=True)
        (OUT_ROOT / args.entry / "r12_settings.json").write_text(json.dumps(att.settings, indent=1) + "\n")
    if dev.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    print(f"[{args.entry}/{args.bench}] task {spec['task']}, batch {bs}, chat {spec['chat']}, chat args {ck}, "
          f"limit {args.limit}, attachment {getattr(att, 'name', None)}, loaded in {t_load:.0f}s", flush=True)
    t0 = time.time()
    res = simple_evaluate(model=lm, tasks=[spec["task"]], num_fewshot=spec["num_fewshot"], batch_size=bs,
                          limit=args.limit, log_samples=True, apply_chat_template=spec["chat"],
                          fewshot_as_multiturn=spec["chat"], confirm_run_unsafe_code=spec["code"],
                          task_manager=task_manager(), bootstrap_iters=args.bootstrap_iters)
    wall = time.time() - t0
    samples = res.pop("samples", {}) or {}
    n = n_items(res)
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if dev.startswith("cuda") else None
    with open(smp_dir / f"{args.bench}.jsonl", "w") as fh:
        for task, rows in samples.items():
            for r in rows:
                fh.write(json.dumps({"task": task, **r}, default=_ser) + "\n")
    (out_dir / f"{args.bench}.json").write_text(json.dumps(res, indent=1, default=_ser) + "\n")
    e = ENTRIES[args.entry]
    meta = {"entry": args.entry, "model": e.model_id, "base_entry": e.base, "bench": args.bench,
            "task": spec["task"], "num_fewshot": spec["num_fewshot"], "apply_chat_template": spec["chat"],
            "fewshot_as_multiturn": spec["chat"], "chat_template_args": ck, "batch_size": bs, "limit": args.limit,
            "device": dev, "dtype": "bfloat16", "items": n, "wall_seconds": wall, "load_seconds": t_load,
            "seconds_per_item": wall / n if n else None,
            "extrapolated_full_seconds": (wall / n * spec["n_full"]) if n and smoke and args.bench != "mmlu"
            else None, "n_full": spec["n_full"], "peak_gpu_gib": peak,
            "attachment": None if att is None else att.stats(), "sandboxed": os.environ.get("LIMBIC_SANDBOX") == "1",
            "network_down": network_down() if spec["code"] else None, "argv": sys.argv,
            "git": git_state(), "versions": versions(), "headline": headline(res, spec["task"]),
            "samples_file": str(smp_dir / f"{args.bench}.jsonl")}
    if smoke and args.bench == "mmlu" and n:
        meta["extrapolated_full_seconds"] = wall / n * spec["n_full"]
    (out_dir / f"{args.bench}.meta.json").write_text(json.dumps(meta, indent=1, default=_ser) + "\n")
    print(f"[{args.entry}/{args.bench}] {n} items in {wall:.0f}s ({wall / max(n, 1):.2f} s/item), peak "
          f"{peak if peak is None else round(peak, 1)} GiB; {meta['headline']}", flush=True)
    print(f"saved {out_dir / (args.bench + '.json')} and .meta.json; samples in {smp_dir}", flush=True)
    return meta


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a = ap.add_argument
    a("--entry", default=None, help="q35 | q35_r12 | q3 | q3_r12 | rg | rg_r13 | rg_r14")
    a("--bench", default=None, choices=sorted(BENCH))
    a("--batch-size", type=int, default=None, help="default per benchmark (mmlu is always 1)")
    a("--limit", type=int, default=None, help="items per task (smoke runs; outputs go under smoke/)")
    a("--device", default="cuda")
    a("--bootstrap-iters", type=int, default=100000, help="lm-eval default (standard errors)")
    a("--samples-dir", default=str(SAMPLES_ROOT))
    a("--sandbox", choices=["auto", "on", "off"], default="auto", help="auto: sandbox the code tasks")
    a("--online", action="store_true", help="do not force the HF offline variables")
    a("--prefetch", action="store_true", help="download every task's data (network on), then exit")
    return ap


def main(argv: list[str] | None = None):
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    if args.prefetch:
        prefetch()
        return None
    if not args.entry or not args.bench:
        raise SystemExit("--entry and --bench are required")
    code = BENCH[args.bench]["code"]
    want_box = args.sandbox == "on" or (args.sandbox == "auto" and code)
    if want_box and os.environ.get("LIMBIC_SANDBOX") != "1":
        cmd = sandbox_cmd(argv)
        print("[sandbox] " + " ".join(cmd[:12]) + " ...", flush=True)
        sys.stdout.flush()
        raise SystemExit(subprocess.run(cmd).returncode)
    if not args.online:
        os.environ.update(OFFLINE)
    if code:
        os.environ["HF_ALLOW_CODE_EVAL"] = "1"
    return run(args)


if __name__ == "__main__":
    main()
