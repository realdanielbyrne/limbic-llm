# Round 5: replication, scale, interference and the must-pass suite

2 Nov 2026 (the notebook entry is marked "interim"; the 6,000-step reruns were added after it). Source: `research/NOTEBOOK.md`, "Round 5: replication, scale, interference and the must-pass suite"; register rows P24–P29, with P21, P23 and P25 revised.

**Question.** Round 4's W1i selected the queried code by content with one seed at tap 21. Round 5 asked: does it replicate on other seeds; where does selection break as the number of stored codes grows; why does exact recall fall for distant facts (decay or interference); does tap 14 learn with more steps; and does W1i pass the must-pass checks (bounded echo, newer event dominates; W1c) and avoid an LM regression (rule E8; W1d)? The search procedure used in rounds 0–5 was written down this round in `research/evolution_protocol.md`, with the queue and push helpers `experiments/evolve/queue.sh` and `sync.sh`.

## Architecture

[`architecture/w1-side-memory.html`](architecture/w1-side-memory.html) ([`.svg`](architecture/w1-side-memory.svg)), copied forward from [round 4](../round4/architecture/w1-side-memory.html). **No structural change** to W1i in the main runs: W1's chain store S plus the event-gated goal field G (`experiments/evolve/w1i_events.py`, `W1iSide`; 3,373,149 parameters). Parts varied only in arms, outlined on the page:
- **Chain address, DG arm** (`--w1i-chain-addressing dg`, 2× expansion, top 5%): 4,029,149 parameters.
- **Clock, CPU suite**: W1i and W1 run with and without the clock in the small what-when model (`experiments/evolve/cpu_suite.py`, which swaps the candidate's loop into `temporal_loop.py`'s `TemporalLoopLM`).

The round-5 page is the starting point for round 6 (`../round6/architecture/w1-side-memory.html`).

## Setup (from the JSONs' `args`)

- **Needle runs:** Qwen3-1.7B-Base, bf16 base with float32 side channels; block window 64 on all 28 layers; scattered layout (`--needle-scatter 8`); seq 512, batch 8, lr 1e-3; tap 21 unless noted; 3,000 or 6,000 steps; seeds 0, 1, 2; 3, 4 or 5 pairs; 128 evaluation sequences, plus fresh batches in the `.by_query.json` files (n = 384 for 3 pairs, 640 for 5).
- **Gap check** (evaluation only, `eval_by_query.py`): the round-4 seed-0 checkpoint (`r4_w1i_t21_pairs3_scatter`) evaluated with 1 and with 3 pairs, n = 768 each, binned by gap.
- **LM run:** WikiText-103, seq 1,024, window 256, batch 4, 1,000 steps, tap 21.
- **CPU suite:** `cpu_suite.py --models w1i,w1i_time,w1,w1_time`, single what-when task, d 64, window 16, τ 16, batch 32, lr 3e-3, 3,000 steps, seed 0.

## Runs

Digit-1 loss / accuracy; exact. Windowed control exact 0.000 in every needle file; full attention 0.977–1.000.

| File | Pairs | Seed | Steps | Tap | Digit 1 | Exact | Register |
|---|---|---|---|---|---|---|---|
| `r5_w1i_t21_p3_seed1` | 3 | 1 | 3,000 | 21 | 0.977 / 0.383 | 0.281 | P25 |
| `r5_w1i_t21_p3_seed2` | 3 | 2 | 3,000 | 21 | 0.982 / 0.461 | 0.391 | P25 |
| `r5_w1i_t21_p3_seed1_6k` (+ `.by_query`) | 3 | 1 | 6,000 | 21 | 0.000 / 1.000 | 0.891 | P25, P21 |
| `r5_w1i_t21_p3_seed2_6k` (+ `.by_query`) | 3 | 2 | 6,000 | 21 | 0.335 / 0.852 | 0.781 | P25, P21 |
| `r5_w1i_t21_p4` | 4 | 0 | 3,000 | 21 | 0.865 / 0.633 | 0.477 | P26 |
| `r5_w1i_t21_p5` (+ `.by_query`) | 5 | 0 | 3,000 | 21 | 0.146 / 0.969 | 0.703 | P26 |
| `r5_w1i_t21_p3_chaindg` | 3 | 0 | 3,000 | 21 | 1.050 / 0.477 | 0.313 | P27 |
| `r5_w1i_t21_p4_chaindg` | 4 | 0 | 3,000 | 21 | 1.400 / 0.438 | 0.242 | P27 |
| `r5_w1i_t14_p3_6k` | 3 | 0 | 6,000 | 14 | 0.706 / 0.703 | 0.602 | P23 |

By queried rank (first … last stored fact), from the `.by_query.json` files:

| File | Digit 1 by rank | Exact by rank | ε all tokens / at first digits |
|---|---|---|---|
| `r5_w1i_t21_p3_seed1_6k` | 1.000 / 1.000 / 1.000 | 0.878 / 0.869 / 0.885 | 0.103 / 0.168 |
| `r5_w1i_t21_p3_seed2_6k` | 0.739 / 0.723 / 0.856 | 0.643 / 0.631 / 0.806 | 0.113 / 0.138 |
| `r5_w1i_t21_p5` | 0.928 / 0.951 / 0.957 / 0.991 / 0.957 | 0.672 / 0.691 / 0.683 / 0.723 / 0.794 | 0.109 / 0.256 |

Gap check (`gapcheck_w1i_scatter_eval_pairs1.json`, `…_pairs3.json`): with 1 code, exact 0.995 overall and 0.988–1.000 in every gap bin up to 451+. With 3 codes, exact by rank 0.765 / 0.905 / 0.969; at gaps 351–400, 0.579 (n = 19) / 0.902 / 0.976.

LM (`r5_w1i_t21_lm`): perplexity 12.29 (windowed 14.62, full 9.01), against 12.01 for the O(T) loop at tap 14 (P5) and 11.53 with the horizon kernel (P12).

CPU suite (`cpu_suite.json`; recall by gap at 20–140 / 140–300 / 300–500; echo = injection ratio over the 520-token rollout; recency probe = newer / older event named):

| Model | Params | What | When | Recall by gap | Echo | Newer / older |
|---|---|---|---|---|---|---|
| W1i + clock | 126,696 | 1.000 | 0.979 | 1.00 / 1.00 / 0.80 | 0.316–0.318 | 0.621 / 0.238 |
| W1i, no clock | 125,095 | 0.154 | 0.846 | 0.24 / 0.00 / 0.20 | 0.456 | 0.133 / 0.125 |
| W1 + clock | 122,075 | 0.137 | 0.861 | 0.32 / 0.11 / 0.20 | 0.251 | 0.102 / 0.078 |
| W1, no clock | 120,474 | 0.160 | 0.854 | 0.16 / 0.05 / 0.10 | 0.467 | 0.105 / 0.129 |

## Results and conclusions

- **P24, Supported (one checkpoint; small per-bin counts).** W1i's long-chain loss is retroactive interference between stored chains, not decay: one stored code is recalled at 0.99–1.00 at every gap, while with three the earlier-stored code is recalled worse at a fixed gap. A capacity limit, not graceful forgetting.
- **P25, Refuted at 3,000 steps (1 of 3 seeds); supported at 6,000.** Seeds 1 and 2 did not learn selection in 3,000 steps (no late second drop); at 6,000 steps seed 1 learned it fully and seed 2 substantially, loss still falling. Selection is slow to learn, not seed-0 luck. **P21** is now Supported across seeds with the longer schedule.
- **P26, Supported for 5 pairs (one seed); 4 pairs partial.** W1i selects among 5 stored codes (digit 1 0.93–0.99 at every rank), with a late loss drop near step 2,100; the 4-pair run was still dropping at step 2,700.
- **P27, Not supported.** DG keys on the chain store did not reduce interference; they did not learn selection at all within 3,000 steps.
- **P23, Partly at 6,000 steps.** Tap 14 learns, more slowly than tap 21.
- **P28, Supported with the clock.** W1i plus the clock is the first W-family candidate to pass the must-pass checks on the CPU model: echo bounded at about 0.32 (reference 0.29–0.35, peak 0.53) and the newer event dominates (0.62 against 0.24), though the older share is above the full design's 0.18. Without the clock W1i does not learn "what"; W1 does not either way.
- **P29, Narrow miss of E8; confounded by the tap.** W1i on WikiText is slightly behind the O(T) loop (12.29 against 12.01, at tap 21 against 14).
- Selection arrives as a sudden late drop in the loss after the chain is learned; learnability, not capability, is the open problem. Daniel's question whether training is a fair test is answered in the notebook entry: training fits the write/read policy offline; every evaluated code is new and is stored at inference by the delta rule, without gradients.

## Corrections and later context

- The seed reruns used the block-fixed scattered task (RV3.F2); seed 0 (round 4) the earlier version.
- The 6,000-step reruns revised P21, P23 and P25 after the interim notebook entry was written.
- **Later rounds:** round 7 found W1i's selection learned in 5 of 13 runs at 6,000 steps, almost all from seed 0, and the best recipe in 1 of 5 seeds (P36); the track's exit criteria became DEC2. Held-out lengths, code counts and natural filler were evaluated in round 6 (P30–P32).
- No round-5 files are listed as superseded or pre-bf16-fix in `results/README.md`.

## Files

- `r5_*.json` with matching `.log`: one per training run. `*.by_query.json`: `eval_by_query.py` output by queried rank and by gap bin (no log).
- `gapcheck_w1i_scatter_eval_pairs{1,3}.json`: evaluation-only gap check of the round-4 checkpoint (no log).
- `cpu_suite.json` / `.log`: the CPU must-pass suite (W1c).
- `architecture/`: the copied-forward W1 page for this round.
- `.pt` checkpoints are not committed (git-ignored; on geof).
- No standalone round summary exists elsewhere in the repo; `research/side_memory_summary.md` covers the whole track.
