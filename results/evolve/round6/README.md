# Round 6a: held-out evaluation of W1i (rule E6, round-0 C6)

2 Nov 2026. Source: `research/NOTEBOOK.md`, "Round 6a: held-out evaluation of W1i (rule E6, round-0 C6)"; register rows P30–P32. This folder is round 6a; round 6b, training on natural filler, is in [`../round6b/`](../round6b/README.md).

**Question.** Evaluation only (Daniel's request): do W1i's trained checkpoints, kept exactly as trained, generalise to inputs they were not trained on? Three axes, each with windowed and full-attention controls at every setting: sequence length (trained at 512), the number of stored codes (trained on 3, or 5), and the filler type (trained on random tokens; tested on natural text).

## Architecture

[`architecture/w1-side-memory.html`](architecture/w1-side-memory.html) ([`.svg`](architecture/w1-side-memory.svg)), copied forward from [round 5](../round5/architecture/w1-side-memory.html). **No structural change, and no training.** The module is round 4's W1i (`experiments/evolve/w1i_events.py`, `W1iSide`, 3,373,149 parameters): W1's successor-bound chain store S plus the event-gated goal field G, the clock, and CA1 injection control; dense chain keys, refractory 0.7, tap 21 in all three checkpoints. The only outlined box is the evaluation input.

Checkpoints evaluated (the `result` field of each JSON):
- **s0:** `results/evolve/round4/r4_w1i_t21_pairs3_scatter` (seed 0, 3 codes, 3,000 steps);
- **s1:** `results/evolve/round5/r5_w1i_t21_p3_seed1_6k` (seed 1, 3 codes, 6,000 steps);
- **p5:** `results/evolve/round5/r5_w1i_t21_p5` (seed 0, trained on 5 codes, 3,000 steps).

Tooling (`experiments/evolve/eval_by_query.py`): new `--seq-len` and `--text-file`; the windowed base and full attention are scored on the same batches as the side-channel model; only the answer positions' logits are computed, so 2,048-token batches fit; candidate flags added after a run are filled from their defaults. Before the sweep, s0 at its training settings reproduced its earlier numbers (exact 0.84, digit 1 0.98 on 64 sequences; notebook).

## Setup

Qwen3-1.7B-Base, bf16 base with float32 side channels; block window 64 on all 28 layers; scattered layout (`scatter` 8); tap 21; 384 sequences per file, scored by queried rank and by gap bin. Natural filler is the WikiText-103 **test** split (1.26M characters, kept on geof, not in the repo), disjoint from the LM runs' training split.

## Runs

Every file is `e6_<checkpoint>_<setting>.json` with a `.log`. `L<n>` = sequence length n with the checkpoint's trained code count (3 for s0/s1, 5 for p5); `P<k>` = k codes at seq 512; `natural` = WikiText-103 test filler at seq 512 with the trained code count. Windowed exact is 0.000 in all 27 files; full attention 0.971–1.000.

| File | Ckpt | Codes | Seq | Filler | Digit 1 | Exact | Digit 1 by rank | Exact by rank | Windowed / full exact | ε overall / first digits |
|---|---|---|---|---|---|---|---|---|---|---|
| `e6_s0_L512` | s0 | 3 | 512 | random | 0.995 | 0.891 | 0.991 / 0.992 / 1.000 | 0.757 / 0.915 / 0.978 | 0.000 / 1.000 | 0.040 / 0.232 |
| `e6_s0_L768` | s0 | 3 | 768 | random | 0.982 | 0.859 | 0.977 / 0.978 / 0.992 | 0.735 / 0.873 / 0.983 | 0.000 / 0.997 | 0.036 / 0.232 |
| `e6_s0_L1024` | s0 | 3 | 1024 | random | 0.990 | 0.896 | 0.992 / 0.977 / 1.000 | 0.786 / 0.907 / 0.992 | 0.000 / 1.000 | 0.034 / 0.231 |
| `e6_s0_L2048` | s0 | 3 | 2048 | random | 0.982 | 0.880 | 0.970 / 0.982 / 0.993 | 0.767 / 0.877 / 0.993 | 0.000 / 0.987 | 0.031 / 0.238 |
| `e6_s0_P1` | s0 | 1 | 512 | random | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 / 1.000 | 0.035 / 0.230 |
| `e6_s0_P2` | s0 | 2 | 512 | random | 0.995 | 0.977 | 0.989 / 1.000 | 0.972 / 0.980 | 0.000 / 1.000 | 0.037 / 0.236 |
| `e6_s0_P4` | s0 | 4 | 512 | random | 0.948 | 0.820 | 0.957 / 0.937 / 0.934 / 0.962 | 0.753 / 0.747 / 0.813 / 0.952 | 0.000 / 0.992 | 0.043 / 0.235 |
| `e6_s0_P5` | s0 | 5 | 512 | random | 0.974 | 0.786 | 0.938 / 0.970 / 0.988 / 0.985 / 0.989 | 0.654 / 0.687 / 0.800 / 0.818 / 0.944 | 0.000 / 0.997 | 0.045 / 0.233 |
| `e6_s0_natural` | s0 | 3 | 512 | natural | 0.286 | 0.086 | 0.313 / 0.254 / 0.291 | 0.031 / 0.079 / 0.150 | 0.000 / 1.000 | 0.174 / 0.276 |
| `e6_s1_L512` | s1 | 3 | 512 | random | 1.000 | 0.878 | 1.000 / 1.000 / 1.000 | 0.878 / 0.869 / 0.885 | 0.000 / 1.000 | 0.103 / 0.168 |
| `e6_s1_L768` | s1 | 3 | 768 | random | 1.000 | 0.896 | 1.000 / 1.000 / 1.000 | 0.871 / 0.873 / 0.949 | 0.000 / 0.997 | 0.101 / 0.168 |
| `e6_s1_L1024` | s1 | 3 | 1024 | random | 1.000 | 0.885 | 1.000 / 1.000 / 1.000 | 0.817 / 0.884 / 0.953 | 0.000 / 1.000 | 0.099 / 0.169 |
| `e6_s1_L2048` | s1 | 3 | 2048 | random | 1.000 | 0.872 | 1.000 / 1.000 / 1.000 | 0.782 / 0.842 / 0.985 | 0.000 / 0.987 | 0.097 / 0.169 |
| `e6_s1_P1` | s1 | 1 | 512 | random | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 / 1.000 | 0.099 / 0.166 |
| `e6_s1_P2` | s1 | 2 | 512 | random | 1.000 | 0.964 | 1.000 / 1.000 | 0.961 / 0.966 | 0.000 / 1.000 | 0.101 / 0.169 |
| `e6_s1_P4` | s1 | 4 | 512 | random | 1.000 | 0.846 | 1.000 / 1.000 / 1.000 / 1.000 | 0.946 / 0.842 / 0.802 / 0.800 | 0.000 / 0.992 | 0.105 / 0.169 |
| `e6_s1_P5` | s1 | 5 | 512 | random | 1.000 | 0.797 | 1.000 / 1.000 / 1.000 / 1.000 / 1.000 | 0.840 / 0.761 / 0.838 / 0.742 / 0.789 | 0.000 / 0.997 | 0.106 / 0.170 |
| `e6_s1_natural` | s1 | 3 | 512 | natural | 0.831 | 0.453 | 0.870 / 0.825 / 0.795 | 0.382 / 0.437 / 0.543 | 0.000 / 1.000 | 0.163 / 0.172 |
| `e6_p5_L512` | p5 | 5 | 512 | random | 0.948 | 0.716 | 0.938 / 0.940 / 0.950 / 0.985 / 0.933 | 0.679 / 0.716 / 0.713 / 0.727 / 0.744 | 0.000 / 0.997 | 0.109 / 0.256 |
| `e6_p5_L768` | p5 | 5 | 768 | random | 0.948 | 0.716 | 0.936 / 0.892 / 0.951 / 0.986 / 0.986 | 0.705 / 0.639 / 0.568 / 0.845 / 0.859 | 0.000 / 0.995 | 0.108 / 0.256 |
| `e6_p5_L1024` | p5 | 5 | 1024 | random | 0.938 | 0.677 | 0.849 / 0.889 / 0.986 / 0.977 / 0.975 | 0.575 / 0.542 / 0.549 / 0.770 / 0.901 | 0.000 / 0.990 | 0.107 / 0.255 |
| `e6_p5_L2048` | p5 | 5 | 2048 | random | 0.932 | 0.646 | 0.831 / 0.895 / 0.944 / 0.979 / 1.000 | 0.385 / 0.558 / 0.625 / 0.787 / 0.836 | 0.000 / 0.971 | 0.106 / 0.255 |
| `e6_p5_P1` | p5 | 1 | 512 | random | 1.000 | 0.995 | 1.000 | 0.995 | 0.000 / 1.000 | 0.107 / 0.256 |
| `e6_p5_P2` | p5 | 2 | 512 | random | 0.995 | 0.958 | 0.989 / 1.000 | 0.939 / 0.975 | 0.000 / 1.000 | 0.108 / 0.255 |
| `e6_p5_P3` | p5 | 3 | 512 | random | 0.992 | 0.857 | 0.983 / 0.992 / 1.000 | 0.835 / 0.846 / 0.885 | 0.000 / 1.000 | 0.108 / 0.256 |
| `e6_p5_P4` | p5 | 4 | 512 | random | 0.974 | 0.818 | 0.935 / 0.968 / 0.989 / 1.000 | 0.785 / 0.779 / 0.824 / 0.876 | 0.000 / 0.992 | 0.109 / 0.256 |
| `e6_p5_natural` | p5 | 5 | 512 | natural | 0.490 | 0.159 | 0.304 / 0.432 / 0.538 / 0.564 / 0.590 | 0.058 / 0.099 / 0.115 / 0.192 / 0.321 | 0.000 / 0.984 | 0.154 / 0.262 |

By gap at 2,048 tokens (`by_gap` in `e6_s0_L2048` / `e6_s1_L2048`; bins 0–614, 615–972, 973–1,331, 1,332–1,689, 1,690+; n = 68 / 90 / 85 / 65 / 76): digit 1 0.985 / 0.978 / 0.976 / 0.985 / 0.987 (s0) and 1.000 in every bin (s1); exact 0.941 / 0.967 / 0.882 / 0.800 / 0.789 (s0) and 0.941 / 0.989 / 0.812 / 0.800 / 0.803 (s1).

## Results and conclusions

- **P30, Supported (2 seeds + the 5-code model).** Length generalises: at 2,048 tokens the queried code's first digit is still selected at 0.98–1.00 in every gap bin, out to gaps of 1,690+ tokens, more than three times the training maximum (502). Exact recall falls gently with gap (0.94 → 0.79) as the chain store takes in more filler writes. This is what rule E6 asks of a fixed-size memory.
- **P31, Supported.** Code count generalises: models trained on 3 codes select the queried one among 4 or 5 (digit 1 0.93–1.00 at every rank). Exact falls with load (the interference of P24); selection does not.
- **P32, Refuted.** Natural filler breaks it: exact 0.09 (s0), 0.45 (s1), 0.16 (p5), while full attention stays at 0.98–1.00. The event detector fires far more on natural text (mean write strength s0 0.04 → 0.17, s1 0.10 → 0.16, p5 0.11 → 0.15), so the goal field is overwritten: the dense-writes failure of round 3. The learned write policy picked up what is rare in random-token filler, not what is worth storing. Seed 1's detector shifts least, and it keeps digit 1 at 0.83.
- The memory works at inference and generalises across length and load; the *policy* for when to write is specific to its training distribution. The notebook proposed round 6b: train on natural or mixed filler, optionally with a write budget, then RULER-style multi-key evaluation (RV2).

## Corrections and later context

- No B-row or bracketed notebook correction applies to round 6a. `results/README.md` lists no round-6 file as superseded or pre-bf16-fix (all runs postdate the float32 fix).
- Round 6b showed that training on natural filler fixes P32 when selection is learned (P33). DEC2 (2 Nov) later made "≥ 0.85 exact on held-out natural and random filler at 512–2048 tokens and 1–5 codes" an exit criterion, citing these axes. RV4.E9 (open) notes that DEC5's domain-shift objection applies equally to the learned gate (P32).

## Files

- `e6_{s0,s1,p5}_{L512,L768,L1024,L2048,P1,P2,P4,P5,natural}.json` (p5 has `P3` in place of `P5`), each with a `.log`: `eval_by_query.py` output (overall, by queried rank, by gap bin, controls, per-sequence rows, mean ε).
- `queue.pending`, `queue.pending.lock`, `queue.status`: the evaluation queue's files (git-ignored).
- `architecture/`: the copied-forward W1 page for this round.
- No `.pt` files: round 6a trained nothing; the checkpoints it read are in `round4/` and `round5/` (not committed).
- No standalone summary of this round exists elsewhere in the repo; `research/side_memory_summary.md` and the RV4 review (`research/reviews/2026-11-04_side_memory/`) cover the whole track.
