"""Round-15 BFCL runner: serve one entry over HTTP (``serve.py``) and run ``bfcl generate`` + ``bfcl evaluate``.

BFCL (``bfcl-eval`` 2026.3.23) lives in its own venv (``~/limbic-data/venvs/bfcl``) and talks to the model as to
any locally served model: ``--skip-server-setup`` with ``LOCAL_SERVER_ENDPOINT`` / ``LOCAL_SERVER_PORT`` pointing at
our OpenAI-compatible server, which hosts the entry from the bench venv (this script runs there too). The harness is
not modified.

Prompt-format handler (BFCL's prompting mode; the same handler for base and modified entries):
  q3, q3_r12     ``Qwen/Qwen3-1.7B``      (QwenHandler, prompt) — the model's own registry entry
  q35, q35_r12   ``Qwen/Qwen3-1.7B``      (QwenHandler, prompt) — no Qwen3.5 entry in this BFCL; Qwen3.5 uses the
                                          same ChatML turn format; ``--local-model-path`` = the Qwen3.5-2B snapshot
                                          (its tokenizer counts tokens)
  rg, rg_r13/14  ``google/gemma-3-1b-it`` (GemmaHandler, prompt) — Gemma turn format, which RecurrentGemma-2b-it
                                          shares; ``--local-model-path`` = the recurrentgemma-2b-it snapshot
Thinking. BFCL's QwenHandler writes the prompt itself and ends it with ``<|im_start|>assistant\\n`` (thinking on; it
splits any ``</think>`` off the reply). Round 15 keeps Qwen thinking off everywhere, so by default (``--thinking
off``) the server appends Qwen's empty thinking block, exactly what the chat template emits with
``enable_thinking=False`` (``serve.py --completion-think-off``); ``--thinking on`` sends BFCL's prompt unchanged.
Decoding: ``--temperature 0`` (greedy; BFCL's default 0.001 is near-greedy sampling), max tokens as BFCL sets them.

Categories: ``single_turn`` (non-live simple python/java/javascript, multiple, parallel, parallel_multiple,
irrelevance; live simple, multiple, parallel, parallel_multiple, irrelevance, relevance). ``--smoke N`` runs the
first N ids of each category (BFCL's ``--run-ids``) and evaluates with ``--partial-eval``.

Outputs:
  /mnt/data/limbic-llm/round15_bench/bfcl/[smoke/]<entry>/   BFCL project root: raw model outputs (result/), score
                                                             files with per-item details (score/), server log
  results/evolve/round15/[smoke/]<entry>/bfcl_<table>.csv    BFCL's summary tables (scores only)
  results/evolve/round15/[smoke/]<entry>/bfcl.json           per-category accuracy and counts, handler, settings,
                                                             versions, git, wall time, server and attachment stats
Capture the console with ``2>&1 | tee results/evolve/round15/<entry>/bfcl.log``.

Usage
  CUDA_VISIBLE_DEVICES=1 ~/limbic-data/venvs/bench/bin/python experiments/bench/run_bfcl.py --entry q3 \\
      2>&1 | tee results/evolve/round15/q3/bfcl.log
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parent
sys.path.insert(0, str(EXP))
from bench.models import ENTRIES  # noqa: E402
from bench.run_lmeval import OUT_ROOT, assert_outside_repo, git_state  # noqa: E402

BFCL_VENV = Path("~/limbic-data/venvs/bfcl").expanduser()
BFCL_ROOT = Path("/mnt/data/limbic-llm/round15_bench/bfcl")
HANDLERS = {"qwen3": "Qwen/Qwen3-1.7B", "qwen35": "Qwen/Qwen3-1.7B", "recurrentgemma": "google/gemma-3-1b-it"}
MAX_BATCH = {"qwen3": 16, "qwen35": 16, "recurrentgemma": 1}   # RecurrentGemma: batched generate is not row-exact


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def snapshot(model_id: str) -> str:
    """The cached snapshot directory (config and tokenizer files are what BFCL reads)."""
    from huggingface_hub import hf_hub_download
    return str(Path(hf_hub_download(model_id, "config.json", local_files_only=True)).parent)


def bfcl_pkg_dir() -> Path:
    out = subprocess.run([str(BFCL_VENV / "bin" / "python"), "-c",
                          "import bfcl_eval, os; print(os.path.dirname(bfcl_eval.__file__))"],
                         capture_output=True, text=True, check=True).stdout.strip()
    return Path(out)


def categories(group: str) -> list[str]:
    out = subprocess.run([str(BFCL_VENV / "bin" / "python"), "-c",
                          "from bfcl_eval.constants.category_mapping import TEST_COLLECTION_MAPPING as M; "
                          f"import json; print(json.dumps(M.get({group!r}, [{group!r}])))"],
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def write_run_ids(project: Path, cats: list[str], n: int) -> dict:
    data = bfcl_pkg_dir() / "data"
    ids = {}
    for c in cats:
        rows = [json.loads(line) for line in (data / f"BFCL_v4_{c}.json").read_text().splitlines() if line.strip()]
        ids[c] = [r["id"] for r in rows[:n]]
    (project / "test_case_ids_to_generate.json").write_text(json.dumps(ids, indent=1))
    return ids


def wait_health(url: str, proc: subprocess.Popen, timeout: float = 900.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise SystemExit(f"server exited with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url + "/health", timeout=5) as r:
                if r.status == 200:
                    return
        except OSError:
            time.sleep(2)
    raise SystemExit("server did not come up")


def get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.loads(r.read())


def bfcl(args_: list[str], env: dict) -> int:
    cmd = [str(BFCL_VENV / "bin" / "bfcl"), *args_]
    print("[bfcl] " + " ".join(cmd), flush=True)
    return subprocess.run(cmd, env=env).returncode


def collect_scores(project: Path) -> dict:
    """Per-category accuracy from BFCL's score files (their first line), no per-item content."""
    out = {}
    for f in sorted((project / "score").rglob("*_score.json")):
        first = f.read_text().splitlines()[0] if f.stat().st_size else "{}"
        try:
            head = json.loads(first)
        except json.JSONDecodeError:
            continue
        cat = f.name.removeprefix("BFCL_v4_").removesuffix("_score.json")
        out[cat] = {k: head.get(k) for k in ("accuracy", "correct_count", "total_count")}
    return out


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entry", required=True, choices=sorted(ENTRIES))
    ap.add_argument("--categories", default="single_turn", help="BFCL category or group (comma separated)")
    ap.add_argument("--smoke", type=int, default=None, help="first N ids per category (outputs under smoke/)")
    ap.add_argument("--thinking", choices=["off", "on"], default="off", help="Qwen thinking (see docstring)")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-batch", type=int, default=None, help="server micro-batch and BFCL threads")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)

    e = ENTRIES[args.entry]
    handler = HANDLERS[e.family]
    mb = args.max_batch or MAX_BATCH[e.family]
    smoke = args.smoke is not None
    project = assert_outside_repo(BFCL_ROOT / ("smoke" if smoke else "") / args.entry)
    out_dir = OUT_ROOT / ("smoke" if smoke else "") / args.entry
    project.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    cats = [c for g in args.categories.split(",") for c in categories(g.strip())]
    run_ids = write_run_ids(project, cats, args.smoke) if smoke else None
    local = snapshot(e.model_id)
    port = free_port()
    think_off = args.thinking == "off" and e.family in ("qwen3", "qwen35")
    srv_cmd = [sys.executable, str(EXP / "bench" / "serve.py"), "--entry", args.entry, "--port", str(port),
               "--max-batch", str(mb), "--device", args.device] + (["--completion-think-off"] if think_off else [])
    env = {**os.environ, "BFCL_PROJECT_ROOT": str(project), "LOCAL_SERVER_ENDPOINT": "127.0.0.1",
           "LOCAL_SERVER_PORT": str(port), "HF_HUB_OFFLINE": "1"}
    t0 = time.time()
    log = open(project / "server.log", "w")
    print(f"[bfcl] {args.entry}: handler {handler}, local path {local}, categories {cats}, max batch {mb}, "
          f"think-off completions {think_off}, temperature {args.temperature}, project {project}", flush=True)
    proc = subprocess.Popen(srv_cmd, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "HF_HUB_OFFLINE": "1"})
    url = f"http://127.0.0.1:{port}"
    try:
        wait_health(url, proc)
        t_gen = time.time()
        gen = ["generate", "--model", handler, "--test-category", ",".join(cats), "--skip-server-setup",
               "--num-threads", str(mb), "--temperature", str(args.temperature), "--local-model-path", local,
               "--allow-overwrite"] + (["--run-ids"] if smoke else [])
        rc_gen = bfcl(gen, env)
        t_gen = time.time() - t_gen
        if rc_gen != 0:
            raise SystemExit(f"bfcl generate failed with code {rc_gen}")
        stats = get_json(url + "/stats")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()
    t_ev = time.time()
    ev = ["evaluate", "--model", handler, "--test-category", ",".join(cats)] + (["--partial-eval"] if smoke else [])
    rc_ev = bfcl(ev, env)
    t_ev = time.time() - t_ev
    tables = {}
    for f in sorted((project / "score").glob("*.csv")):
        dst = out_dir / f"bfcl_{f.stem}.csv"
        shutil.copyfile(f, dst)
        with open(f) as fh:
            tables[f.stem] = list(csv.DictReader(fh))
    scores = collect_scores(project)
    n_items = sum(v["total_count"] or 0 for v in scores.values())
    ver = subprocess.run([str(BFCL_VENV / "bin" / "python"), "-c",
                          "import importlib.metadata as m; print(m.version('bfcl-eval'))"],
                         capture_output=True, text=True).stdout.strip()
    rep = {"entry": args.entry, "model": e.model_id, "base_entry": e.base, "harness": f"bfcl-eval {ver}",
           "handler": handler, "mode": "prompt", "local_model_path": local, "categories": cats,
           "thinking": "off" if think_off else ("on" if e.family != "recurrentgemma" else "n/a"),
           "temperature": args.temperature, "max_batch": mb, "smoke_ids_per_category": args.smoke,
           "returncodes": {"generate": rc_gen, "evaluate": rc_ev}, "items": n_items,
           "generate_seconds": t_gen, "evaluate_seconds": t_ev, "wall_seconds": time.time() - t0,
           "seconds_per_item": t_gen / n_items if n_items else None, "scores": scores, "tables": tables,
           "server": stats, "argv": sys.argv, "git": git_state(), "project_root": str(project),
           "run_ids": run_ids}
    (out_dir / "bfcl.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(f"[bfcl] {args.entry}: {n_items} items, generate {t_gen:.0f}s ({rep['seconds_per_item'] or 0:.2f} s/item); "
          f"per category: " + ", ".join(f"{k} {v['accuracy']}" for k, v in scores.items()), flush=True)
    print(f"saved {out_dir / 'bfcl.json'} and bfcl_*.csv; raw outputs in {project}", flush=True)
    return rep


if __name__ == "__main__":
    main()
