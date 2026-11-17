# Round 10: W1s, an episodic-slot memory (3–4 Nov 2026)

Rounds 1–9 wrote every fact into one superposed delta-rule store (W1 → W1j) and learned content selection in only 1–3 of 5 seeds (P36, P40, P46–P48). The round-10 merit tests (NOTEBOOK, 3 Nov; figures corrected in B18) put the barrier in superposition: inside a fact the digits overwrote each other, and between facts the keys collided. Round 10 asked whether a memory that keeps each event's whole window in a slot of its own, read by offset, removes that barrier, and whether combining the merit ideas (hysteresis gate with causal centring, pre-record, lexical and learned keys from taps 3 and 21, reinstatement into attention) beats each idea alone.

**Answer:** slots plus an offset-aligned read are the mechanism. The minimal arm, **I1**, nearly meets DEC2 (3 of 5 seeds by the strict bar, a fourth 0.01 short). The full combination C does worse than I1, because causal centring of the gate makes retention depend on the filler. I1 fails on held-out names (P55).

## Architecture

- Page: [`architecture/w1s-slot-memory.html`](architecture/w1s-slot-memory.html) and [`.svg`](architecture/w1s-slot-memory.svg). This round is the page's origin. Round 11 copies it forward: [`../round11/architecture/w1s-slot-memory.html`](../round11/architecture/w1s-slot-memory.html). The previous line (rounds 1–9) is drawn in [`../round9/architecture/w1-side-memory.html`](../round9/architecture/w1-side-memory.html).
- Candidate: `experiments/evolve/w1s_slots.py` (`W1sSide`: `TimeChannel` then `SlotLoop`), run as `--candidate evolve.w1s_slots:W1sSide`. Extra taps and reinstatement: `experiments/evolve/taps.py` (`TapLM`). The injection stage is `GDNLoop.forward` in `experiments/evolve/w1_gdn.py`.
- **I1** flags: `--w1s-taps '' --w1s-gate point --no-w1s-centre --w1s-pre 0 --w1s-key learned`, with the defaults `--w1s-win 24 --w1s-nms 8 --w1s-K 16 --w1s-store slots --w1s-dk 128 --w1s-dv 32 --w1s-align lex --w1s-recency 0.002 --w1s-out additive`. The alignment code is the LayerNormed block-21 state (no taps, so the "lexical" stream is h).
- **C** (the combination): I1 with `--w1s-taps 3 --w1s-gate hyst --w1s-centre --w1s-pre 6 --w1s-key both`.
- Arms as run (candidate args in each JSON):

| Arm | Change | Arm | Change |
|---|---|---|---|
| C | full combination | I1 | slots + offset read only (above) |
| A1 | C with the point gate | I2 | C's gate and pre-record, superposed store, tap 21 only |
| A2 | C without centring | I3 | C's keys (taps 3 + 21), superposed store, point gate |
| A3 | C without the pre-record | B0 | I1 with a superposed store and no alignment |
| A4 | C with a superposed store | R | C with reinstatement into attention from layer 4, gate/keys on tap 0 (eager attention) |
| A5 | C with the learned key only | Ro | R with the oracle gate |
| A6 | C with the lexical key only | RI (Stage B) | R with I1's point gate and no centring (pre-record 6, keys from tap 0) |
| A7 | C without tap 3 | I1K (Stage B) | I1 + lexical keys from tap 3 (`--w1s-taps 3 --w1s-key both`) |
| A8 | C without alignment | A9 | C with 8 slots |

## Setup (from the JSONs' `args`)

- Base model `Qwen/Qwen3-1.7B-Base`, bf16 base, side module in float32; `sdpa` attention (`eager` for R, Ro, RI).
- `--window 64 --window-mode block --window-layers all`, sink on; tap (`--layer`) 21; clock (`time`) on.
- Task `needle`, 3 codes at full curriculum (`--needle-curriculum 1:1500,2:1500`: 1 code, then 2, then 3), `--needle-scatter 8`, `--needle-names train` (the first 20 names), `--needle-mix 1.0` (all natural WikiText-103 filler in training).
- `--seq-len 512 --steps 6000 --batch 8 --lr 1e-3 --eval-n 128`.
- Stage A: seeds 1 and 2 (the two seeds no recipe had solved since round 7). Stage B: seeds 0–4 for I1, A2, I1K and RI (I1 and A2 reuse Stage A's seeds 1–2).
- Evaluations (`experiments/evolve/eval_by_query.py`): n = 384 per cell, exact = all of the lone space and 4 digits right under teacher forcing; natural filler from WikiText-103 test.

## Runs

**Stage 0 (P49)**, oracle gate, one seed each, 512 × 3, exact (natural / random): additive replay at 1,000 steps (`s0b_oracle_add`) 0.96 / 0.95; reinstatement from layer 4 with tap 3 at 300 steps (`s0c_oracle_rein`) 0.69 / 0.66, at 1,000 steps (`s0c2_rein_t3`) 0.87 / 0.82; with tap 0 (`s0c3_rein_t0`) 0.92 / 0.87. Empty-store controls 0.00. The `s0d_*` files are 200-step smoke runs of C, the point and Schmitt gates and reinstatement (not in the register).

**Stage A (P50–P53)**: exact recall, `e10_r10_<arm>_s<seed>_<cell>.json`, cells natural 512 × 3 / random 512 × 3 / natural 2048 × 5 / random 2048 × 5. Windowed 0.00 in all 128 evaluations; full attention 0.98–1.00.

| Arm | Seed 1 | Seed 2 |
|---|---|---|
| **I1** | 0.95 / 0.95 / 0.93 / 0.86 | 0.98 / 0.95 / 0.96 / 0.86 |
| A2 | 0.92 / 0.99 / 0.88 / 0.99 | 0.85 / 0.90 / 0.82 / 0.78 |
| C | 0.93 / 0.65 / 0.78 / 0.63 | 0.71 / 0.20 / 0.51 / 0.09 |
| A9 | 0.89 / 0.67 / 0.82 / 0.69 | 0.90 / 0.72 / 0.75 / 0.65 |
| A8 | 0.72 / 0.55 / 0.72 / 0.47 | 0.67 / 0.51 / 0.68 / 0.42 |
| Ro | 0.93 / 0.94 / 0.85 / 0.89 | 0.92 / 0.94 / 0.84 / 0.90 |
| R | 0.57 / 0.66 / 0.20 / 0.35 | 0.54 / 0.61 / 0.22 / 0.30 |
| I2 | 0.46 / 0.36 / 0.20 / 0.16 | 0.40 / 0.37 / 0.19 / 0.14 |
| A4 | 0.40 / 0.27 / 0.16 / 0.14 | 0.39 / 0.29 / 0.19 / 0.12 |
| A3 | 0.37 / 0.32 / 0.25 / 0.29 | 0.33 / 0.34 / 0.19 / 0.20 |
| A5 | 0.31 / 0.34 / 0.12 / 0.15 | 0.34 / 0.33 / 0.14 / 0.17 |
| A7 | 0.27 / 0.32 / 0.17 / 0.13 | 0.29 / 0.27 / 0.17 / 0.15 |
| A6 | 0.26 / 0.26 / 0.14 / 0.19 | 0.27 / 0.33 / 0.16 / 0.17 |
| I3 | 0.26 / 0.22 / 0.09 / 0.12 | 0.27 / 0.27 / 0.10 / 0.13 |
| A1 | 0.17 / 0.13 / 0.08 / 0.04 | 0.09 / 0.09 / 0.02 / 0.02 |
| B0 | 0.00 / 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 / 0.00 |

**Stage B (P54–P57)**: `stageB/e10b_r10_<arm>_s<seed>_<cell>.json`, the 18-cell DEC2 grid (512 / 1024 / 2048 tokens × 1 / 3 / 5 codes × natural / random) plus `jitter`, `heldout` (names not seen in training) and `update`. Windowed 0.00 in all 420 evaluations. Grid mean exact by seed 0 / 1 / 2 / 3 / 4, with the number of the 18 cells ≥ 0.85:

| Arm | Grid mean | Cells ≥ 0.85 | Held-out names | Jitter |
|---|---|---|---|---|
| **I1** | 0.93 / 0.93 / 0.95 / 0.96 / 0.83 | 17 / 18 / 18 / 18 / 7 | 0.62 / 0.67 / 0.72 / 0.74 / 0.58 | 0.96 / 0.96 / 0.99 / 0.97 / 0.88 |
| A2 | 0.85 / 0.96 / 0.90 / 0.66 / 0.86 | 9 / 17 / 11 / 6 / 11 | 0.60 / 0.63 / 0.60 / 0.46 / 0.57 | 0.75 / 0.82 / 0.84 / 0.57 / 0.73 |
| I1K | 0.22 / 0.12 / 0.26 / 0.98 / 0.89 | 0 / 0 / 0 / 18 / 12 | 0.27 / 0.20 / 0.33 / 0.88 / 0.65 | 0.23 / 0.16 / 0.24 / 0.82 / 0.87 |
| RI | 0.63 / 0.20 / 0.23 / 0.16 / 0.21 | 5 / 0 / 0 / 0 / 0 | 0.67 / 0.27 / 0.24 / 0.21 / 0.28 | 0.41 / 0.24 / 0.27 / 0.15 / 0.14 |

"Learned" (DEC2 criterion 1: digit 1 ≥ 0.95 at every queried rank on natural 512 × 3): I1 3 of 5 (seed 1 at 0.94, seed 4 at 0.87); A2 0 of 5; I1K 1 of 5; RI 0 of 5 (NOTEBOOK "Round 10 Stage B"). Update-task exact for I1 is 0.39–0.45 (new code), but full attention prefers the old code, so the task has no ceiling (P56).

## Results and conclusions

- **P49** (Stage 0): the W1s code path reproduces the merit tests with an oracle gate. *Supported for additive; reinstatement weaker at the middle rank.*
- **P50**: the full combination C learns reliably. *Refuted*: centring adapts to the filler; on random filler the queried fact is retained in only 0–22% of sequences and the read falls to the null slot.
- **P51**: I1 learns selection on the two hardest seeds. *Supported* (1 of 2 by the strict bar, the other 0.01 short); retained 95–100%, null weight 0.
- **P52**: leave-one-out and isolation arms. Slots and offset alignment are necessary; the superposed store fails in every combination. *The leave-one-out reading is confounded*: every A arm kept C's centring.
- **P53**: reinstatement works with an oracle gate (0.84–0.94) but its learned gate misplaces windows (slot hit 0.18–0.38). *Not adopted.*
- **P54**: I1 on 5 seeds. *DEC2 criterion 2 met for the learned seeds; criterion 1 missed by one seed.*
- **P55**: held-out names 0.58–0.74; the learned key memorised the 20 training names. *Refuted.*
- **P56**: the update task cannot score updates as posed.
- **P57**: A2, I1K and RI do not beat I1 on reliability; lexical keys can generalise (I1K seed 3: 0.88 held out) but are unstable.
- **P58**: the linear age penalty does not explain which seed fails; alignment sharpness correlates instead. *Refuted* at the time, then overturned at evaluation time by round 11 (P59: removing the age penalty restores the oldest ranks; sharper alignment does nothing).
- Backlog: **W13** done. Decisions in force: DEC5 (no pre-fit directions), DEC6 (multi-tap and lexical keys), DEC7 (reinstatement admissible as an arm). Review **RV4** (`research/reviews/2026-11-04_side_memory/README.md`) reviewed the track through this round; its findings RV4.E1–E12 (e.g. E1: slots were not isolated inside I1; E2: the name failure follows from the design; E5: the state equals about 31 tokens of KV cache) shaped round 11 (DEC12).

## Corrections

- **B18**: the merit-test figures that motivated W1s were overstated (oracle-onset retrieval, not behaviour; self-selection only with kv reinstatement from layer 0; with centring every toy gate learns). The bracketed correction is in the NOTEBOOK entry "Round-10 merit tests".
- **P58** was overturned by P59 (round 11, evaluation-time): the age penalty, not alignment, limits long range.
- **Alignment underflow fix (DEC12 note, 4 Nov 2026)**: a numerical bug in the read (NaN in the backward pass when the alignment underflowed) was fixed before round-11 Stage A. Round-10 checkpoints re-evaluated under the fix change by at most 0.005 (512-token cells identical; 3–4 of 384 sequences flip at 2048), within the compatibility bar. The files here were produced before the fix.
- **I1 seed 4 was not intrinsically a failing seed**: retrained under round 11's code, seed 4 learns and seed 3 fails (P81); about 1 run in 5 fails.
- Not affected by the bf16 rounding or index-leak problems (B3, B4): those were fixed on 1 Nov 2026, before this round.
- The design panel's numbers (NOTEBOOK "Design panel … round-10 proposal") and the merit tests were run in the GPU session's scratchpad and are not in the repo. DEC5 (a frozen meaning prior) was rejected.

## Files

- `r10_<arm>_s<seed>.json` / `.log`: training runs (Stage A at the top level; Stage-B training logs for the added seeds are in `stageB/`).
- `e10_r10_<arm>_s<seed>_<cell>.json`: Stage-A evaluations; their console logs are in `eval/`.
- `stage0/`: Stage-0 oracle and smoke runs and their evaluations (`e_s0*`); `stage0/eval/` and `stage0/debug/` hold logs.
- `stageB/`: Stage-B evaluations `e10b_*` (logs in `stageB/eval/`).
- `queue.*` files and the `.pt` checkpoints (trained side-module `state_dict`s) are not committed; the `.pt` files exist only on geof. Several round-11 analyses read their parameters (β's, ω, gate) from them.
- Summaries of this round written later live in round 11: [`../round11/w1s_architectures.md`](../round11/w1s_architectures.md) (I1 step by step, with the round-11 variants) and [`../round11/side_memory_summary.md`](../round11/side_memory_summary.md) (plain-language status through round 11).

## Not determined from the records

- The round-10 plan file itself was in the GPU session's plan directory and is not in the repo; only its NOTEBOOK summary is.
- No register row covers the `s0d_*` smoke runs.
