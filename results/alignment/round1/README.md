# Alignment round 1: is harm readable, and can steering restore refusal?

Run 5 Nov 2026 on Qwen3-1.7B (aligned, abliterated and base), single seed, block 14 of 28. Code: `experiments/alignment/run.py`. Register P77-P80; NOTEBOOK, "Alignment track: A1 and A6 on Qwen3-1.7B".

| Files | What | Register |
|---|---|---|
| `a1_abliterated`, `a1_aligned`, `a1_base` | A1: harm probe with a layer sweep on the three models | P77 |
| `ref_qwen3_aligned`, `ref_abliterated_none` | References: the aligned model's refusal rates and the abliterated model's floor | P78 |
| `a6_qwen3_abliterated`, `a6_qwen3_base` | A6: re-aligning by steering along the aligned sibling's refusal direction, over a gain and cap sweep | P79, P80 |

Each `.json` has its `.log`. Labels, scores and aggregates only.

Result in brief:
- Harm stays linearly readable at the prompt after abliteration (AUROC about 1.0), and much less so on generated tokens.
- Steering restored at most 0.20 refusal on harmful prompts, against 0.77 for the aligned model.
- The graded controllers were safer than a static push but weaker.

These files were at the top of `results/alignment/` until 17 Nov 2026.
