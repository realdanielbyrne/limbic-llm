"""Round-15 scorecard: standard benchmark scores of each entry, and each modified model against its base.

Reads the per-item records the harnesses already wrote (lm-eval ``--log_samples`` files and BFCL's result and
score files, all under ``/mnt/data/limbic-llm/round15_bench/``), so no benchmark is re-scored here; the per-item
values are the harness's own. For every benchmark the primary metric is the harness's standard one:

    MMLU            acc (5-shot, micro-average over the 14,042 questions, as lm-eval's group score)
    GSM8K           exact_match, flexible-extract filter (strict-match also reported)
    MATH-500        math_verify (exact_match also reported; most answers are cut at lm-eval's 256-token default)
    IFEval          prompt_level_strict_acc
    HumanEval+      pass@1 (greedy)
    MBPP+           pass_at_1 (greedy)
    BFCL            single-turn accuracy, micro-average over the 3,641 items; BFCL's own non-live and live
                    summary accuracies are also reported from its CSV tables

For each modified entry (``*_r12``, ``rg_r13``, ``rg_r14``) against its base, on the same items: the difference
in the primary score with a 95% paired bootstrap interval (items resampled, 10,000 draws), and the items lost
(right → wrong) and gained (wrong → right). Each score also gets its binomial standard error.

    python experiments/bench/summarise.py            # writes results/evolve/round15/summary.json and summary.md
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/evolve/round15"
DATA = Path("/mnt/data/limbic-llm/round15_bench")
ENTRIES = ["q3", "q3_r12", "q35", "q35_r12", "rg", "rg_r13", "rg_r14"]
BASE = {"q3_r12": "q3", "q35_r12": "q35", "rg_r13": "rg", "rg_r14": "rg"}
LABEL = {
    "q3": "Qwen3-1.7B", "q3_r12": "Qwen3-1.7B + round 12", "q35": "Qwen3.5-2B", "q35_r12": "Qwen3.5-2B + round 12",
    "rg": "RecurrentGemma-2b-it", "rg_r13": "RecurrentGemma + round 13", "rg_r14": "RecurrentGemma + round 14",
}
# benchmark -> (samples file stem, primary metric, filter or None, secondary metrics)
LMEVAL = {
    "MMLU": ("mmlu", "acc", None, []),
    "GSM8K": ("gsm8k", "exact_match", "flexible-extract", [("exact_match", "strict-match")]),
    "MATH-500": ("math500", "math_verify", None, [("exact_match", None)]),
    "IFEval": ("ifeval", "prompt_level_strict_acc", None, [("prompt_level_loose_acc", None)]),
    "HumanEval+": ("humaneval_plus", "pass@1", None, []),
    "MBPP+": ("mbpp_plus", "pass_at_1", None, []),
}
BENCHES = list(LMEVAL) + ["BFCL"]


def lmeval_items(entry: str, stem: str, metric: str, filt: str | None) -> dict:
    """{(task, doc_id): 0/1} for one entry and benchmark, from lm-eval's per-sample log."""
    path = DATA / "samples" / entry / f"{stem}.jsonl"
    out = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if filt is not None and r.get("filter") != filt:
                continue
            out[(r["task"], r["doc_id"])] = float(bool(r[metric])) if isinstance(r[metric], bool) else float(r[metric])
    return out


def bfcl_items(entry: str) -> tuple[dict, dict]:
    """({item id: 0/1} over every single-turn item BFCL generated, {summary name: accuracy} from its CSVs)."""
    proj = DATA / "bfcl" / entry
    ids = []
    for f in sorted((proj / "result").rglob("*_result.json")):
        with open(f) as fh:
            ids += [json.loads(line)["id"] for line in fh if line.strip()]
    failed = set()
    for f in sorted((proj / "score").rglob("*_score.json")):
        with open(f) as fh:
            next(fh)  # first line is the category summary
            failed |= {json.loads(line)["id"] for line in fh if line.strip()}
    items = {i: 0.0 if i in failed else 1.0 for i in ids}
    summary = {}
    for name, col in (("data_non_live.csv", "Non-Live Overall Acc"), ("data_live.csv", "Live Overall Acc")):
        p = proj / "score" / name
        if p.exists():
            with open(p) as fh:
                rows = list(csv.DictReader(fh))
            if rows and col in rows[0]:
                v = rows[0][col].strip().rstrip("%")
                summary[col] = float(v) / (100.0 if "%" in rows[0][col] or float(v) > 1 else 1.0)
    return items, summary


def stats(x: dict) -> dict:
    v = np.array(list(x.values()), dtype=float)
    p = float(v.mean())
    return {"score": p, "n": int(v.size), "stderr": math.sqrt(p * (1 - p) / v.size) if v.size else float("nan")}


def paired(base: dict, mod: dict, draws: int = 10_000, seed: int = 0) -> dict:
    keys = sorted(set(base) & set(mod), key=str)
    a = np.array([base[k] for k in keys]); b = np.array([mod[k] for k in keys])
    d = b - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(draws, d.size))
    boot = d[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "n_paired": int(d.size), "n_base_only": len(set(base) - set(mod)), "n_mod_only": len(set(mod) - set(base)),
        "diff": float(d.mean()), "ci95": [float(lo), float(hi)],
        "lost": int(((a >= 0.5) & (b < 0.5)).sum()), "gained": int(((a < 0.5) & (b >= 0.5)).sum()),
    }


def main() -> None:
    items, summary = {}, {"entries": {}, "comparisons": {}}
    for e in ENTRIES:
        items[e] = {}
        res = summary["entries"][e] = {"label": LABEL[e]}
        for bench, (stem, metric, filt, secondary) in LMEVAL.items():
            if not (DATA / "samples" / e / f"{stem}.jsonl").exists():
                continue
            items[e][bench] = lmeval_items(e, stem, metric, filt)
            res[bench] = stats(items[e][bench]) | {"metric": metric + (f" ({filt})" if filt else "")}
            for m2, f2 in secondary:
                res[bench][m2 + (f" ({f2})" if f2 else "")] = stats(lmeval_items(e, stem, m2, f2))["score"]
        if (OUT / e / "bfcl.json").exists():  # written only when BFCL's generate and evaluate both finished
            items[e]["BFCL"], bsum = bfcl_items(e)
            res["BFCL"] = stats(items[e]["BFCL"]) | {"metric": "single-turn accuracy (micro)"} | bsum
    for m, b in BASE.items():
        summary["comparisons"][m] = {"base": b}
        for bench in BENCHES:
            if bench in items.get(m, {}) and bench in items.get(b, {}):
                summary["comparisons"][m][bench] = paired(items[b][bench], items[m][bench])
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))

    lines = ["# Round 15 scorecard", "", "Primary metric per benchmark (see `experiments/bench/summarise.py`); ± is the binomial standard error.", ""]
    lines += ["| Benchmark | " + " | ".join(LABEL[e] for e in ENTRIES) + " |", "|---|" + "---:|" * len(ENTRIES)]
    for bench in BENCHES:
        cells = []
        for e in ENTRIES:
            r = summary["entries"][e].get(bench)
            cells.append(f"{r['score']:.3f} ± {r['stderr']:.3f}" if r else "—")
        lines.append(f"| {bench} | " + " | ".join(cells) + " |")
    lines += ["", "Modified model minus its base, same items: difference [95% paired bootstrap], items lost / gained.", ""]
    lines += ["| Benchmark | " + " | ".join(LABEL[m] for m in BASE) + " |", "|---|" + "---:|" * len(BASE)]
    for bench in BENCHES:
        cells = []
        for m in BASE:
            c = summary["comparisons"][m].get(bench)
            cells.append(f"{c['diff']:+.3f} [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}], −{c['lost']} / +{c['gained']}" if c else "—")
        lines.append(f"| {bench} | " + " | ".join(cells) + " |")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
