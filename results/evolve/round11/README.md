# Round 11: time, compression and generalisation in W1s, one change at a time (4–6 Nov 2026)

Round 10 found the recipe (I1: slots plus an offset-aligned read) and two weaknesses: the oldest facts in long sequences on one seed, and names never seen in training. Round 11 asked which single changes to I1 fix them or make it cheaper, without breaking anything else: time as data instead of a linear age penalty (Daniel: "LLMs went away from distance-based position encoding to RoPE"), compression of the stored windows, name generalisation, a training signal for the write gate from full attention, other write gates, and where the memory should tap the model. Stage 0 ran evaluation-time gates on round-10 checkpoints; Stage A trained 16 single-change arms; Stage A2 retrained I1 under the current code as a noise floor and decomposed the Stage-A winners; a tap sweep moved the main tap through the model.

**Answer:** against I1 retrained under the same code, no single change is better beyond run-to-run noise (P85), and about 1 run in 5 fails whichever the seed (P81). Removing the age penalty buys length and costs updates. The point gate beats the hysteresis and Schmitt gates. Two useful levers: a 64-d alignment code started from a fitted one (19× less state, same recall, better updates; P86), and tap 7 (recall as at tap 21, better language modelling; P87, P88). Held-out names stay at about 0.70–0.73. Phase 3 (the factorial) and the 10-seed Stage B were not run.

## Architecture

- Page: [`architecture/w1s-slot-memory.html`](architecture/w1s-slot-memory.html) and [`.svg`](architecture/w1s-slot-memory.svg), copied forward from round 10's origin page ([`../round10/architecture/w1s-slot-memory.html`](../round10/architecture/w1s-slot-memory.html)); the stages this round changed or tested are outlined, and the table gives each one's change, test and result.
- Candidate: `experiments/evolve/w1s_slots.py` (`W1sSide`), with the round-11 flags (`--w1s-recency-form`, `--w1s-time-feat`, `--w1s-code`, `--w1s-keep*`, `--w1s-lex-init`, `--w1s-align-init`, `--w1s-key native`, `--w1s-gate-norm`, `--w1s-replay pointer`, `--w1s-align-stream`). Defaults are bitwise identical to round 10.
- Training-time teachers: `experiments/evolve/teacher.py` (A14 self-distillation, A15 attention-mass admission target). Taps: `taps.py`. Diagnostics and toys: `fit_code.py` (G0.5 fitted code), `diag_teacher_attention.py`, `toy_time.py` (G0.8), `toy_keep.py`, `diag_gate_init.py`. Reading: `analyse_round.py`. Evaluation: `eval_by_query.py` (`--ctrl-conds`, update forms, paraphrases, decoys).
- Plain-language and technical summaries of the architecture written during this round (copied here verbatim; the originals stay in `research/`, and their relative links point into `research/`):
  - [`w1s_architectures.md`](w1s_architectures.md): I1 step by step, with a worked example, and its five strongest Stage-A variants (A11, A1b, A12, A15, A1), as of 5 Nov 2026 (interim Stage-A numbers, before Stage A2).
  - [`side_memory_summary.md`](side_memory_summary.md): the side-memory track in plain language, through round-11 Stage A2.
- Arms (I1 plus one change; flags from each JSON's `candidate.args`):

| Arm | Change | Arm | Change |
|---|---|---|---|
| A0 (A2) | no age penalty (`--w1s-recency-form none`) | A11 | `--w1s-taps 3 --w1s-key both --w1s-lex-init -2` |
| A1 | rotary slot time, no penalty | A11a (A2) | block-3 alignment code only (`--w1s-taps 3 --w1s-key-taps 21 --w1s-align-stream 3`) |
| A1b | ordinal rank feature, no penalty | A11k (A2) | two-block gate and key only (`--w1s-taps 3 --w1s-align-stream h`) |
| A1blin (A2) | ordinal rank, penalty kept | A12 | `--w1s-align-init 3.68` |
| A2 | supr: content-gated supersession in the read | A13 | native keys: the model's own K/Q at layer 21 |
| A4 | no TimeChannel (`time: false`) | A14 | self-distillation from full attention on half the steps |
| A5 | learned 64-d alignment code, from scratch | A15 | `--admit-target teacher --admit-weight 1.0` |
| A6 | learned keep, 8 of 24 entries | I1sup | superposed store |
| A7 | 12-entry windows | I1noal | no alignment |
| A8 | 12 entries, K = 64, ordinal, 64-d code | C5r (A2) | A5 started from the fitted code (`--init-from` the G0.5 `W_z`) |
| A10 | 2,000-name synthetic pool for training | C6v (A2) | fixed value-norm keep 8 |
| Ghyst i/s, Gschmitt i/s (A2) | hysteresis / Schmitt gate, `--w1s-gate-norm init` / `seq` | Rptr, Rlearned (A2) | pointer replay; alignment in the learned key space |

"(A2)" marks arms trained in Stage A2; the others are Stage-A arms. A3 (supw) was dropped at G0.3 and A9 (an order task) at G0.7.

## Setup (from the JSONs' `args`)

- As round 10: `Qwen/Qwen3-1.7B-Base`, bf16 base, side module float32; `--window 64 --window-mode block`, all layers, sink; `--layer 21` (the tap sweep varies it); `needle` task, `--needle-scatter 8`, `--needle-curriculum 1:1500,2:1500`, 3 codes, `--needle-names train` (A10: `pool`), `--seq-len 512 --steps 6000 --batch 8 --lr 1e-3`.
- Seeds: Stage A 1 and 4; Stage A2 1, 2 and 4 (I1 also 3, and seed 4 with another initialisation, `a2_I1_s4i`); tap sweep 1 and 4.
- Evaluation: 37 cells per Stage-A/A2 run (the 18-cell DEC2 grid; 4096 × 8/16/24 and 8192 × 32 robustness cells; held-out names; jitter; paraphrases 1–4; 20 decoys; update cells `updnew`, `updnow`, `updsame` at 512 and 2048, `updk2`, `updk3`), n = 384 on deciding cells and 96 on robustness cells, each with windowed, empty-store and shuffle controls in the same pass (`--ctrl-conds`). The tap sweep uses 8 cells.
- E8 (language modelling): WikiText-103, `--task lm --window 256 --seq-len 1024 --steps 1000 --batch 4`.

## Runs

**Stage 0** (`stage0/`, P59–P67; evaluation-time diagnostics on round-10 checkpoints, rule E6). Of 257 evaluations none is void; `compat_*` re-evaluations reproduce round 10 sequence for sequence.

| Gate | Outcome | Register |
|---|---|---|
| G0.1 `g01_*` | Removing the age penalty lifts I1's oldest rank at random 2048 × 5 from 0.64–0.72 to 0.95–0.99 (seed 4 0.24 → 0.78); sharper alignment changes nothing. Not passed as worded | P59 |
| G0.2 `g02_*`, `sel_*`, `plan_*` | Every penalty form trades length against updates; none meets 4096 × 8 ≥ 0.80 with stale ≤ 0.10 | P60 |
| G0.3 `g03_*` | supw false matches 3.1–4.1% on held-out names: A3 dropped | P62 |
| G0.4 `g04_*` | Value-norm top 8 matches the full window (at worst −0.04) | P63 |
| G0.5 `g05_*` | A fitted 64-d code matches the 2048-d code on average, with 19× less state | P64 |
| G0.6 `g06_*` | K = 64 coverage 0.98–1.00; exact then limited by slot hit | P65 |
| G0.7 `g07_*` | No update or order phrasing has a full-attention ceiling (full 0.07–0.44) | P61 |
| G0.8 `g08_toy_time*` | CPU toy: rope, ordinal and concatenated time all learn at the training length; only ordinal generalises at 2× and 4× | P66 |
| Keep toy `toy_keep.json` | Learned keep scorer finds the digits in 7 of 10 seeds (strong direction) | P67 |

**Stage A** (`r11_<arm>_s{1,4}.json`, evaluations `eval/e11_r11_*`, I1 references `eval/e11ref_r10_I1_*` re-evaluated from round-10 checkpoints; P68–P76). Paired differences in exact against I1 with 95% intervals (DEC11); seed 4 against I1's learned seeds 0, 2 and 3. From the NOTEBOOK entry "Round 11 Stage A" (= is a tie):

| Arm | Seed 1: grid / names / query / updates | Seed 4: grid / names |
|---|---|---|
| A15 | +0.024 / +0.047= / +0.076 / +0.004= | +0.023 / +0.026= |
| A11 | +0.046 / −0.021= / −0.056 / −0.052 | +0.023 / −0.073 |
| A1b | +0.020 / −0.010= / +0.045 / −0.240 | +0.022 / +0.042= |
| A12 | +0.013 / +0.003= / +0.077 / −0.059 | +0.005 / +0.021= |
| A1 | +0.021 / −0.091 / 0.000= / −0.104 | −0.018 / −0.193 |
| A7 | −0.018 / −0.052= / −0.004= / −0.012= | −0.012 / −0.068 |
| A4 | +0.006= / +0.023= / +0.095 / −0.014= | −0.218 / −0.125 |
| A6, A5, A8 | grid −0.03 / −0.13 / −0.18 | grid −0.40 / −0.69 / −0.08 |
| A10, A13, A14 | grid −0.33 / −0.74 / −0.44 | grid −0.32 / −0.48 / −0.06 |
| A2, I1sup, I1noal | grid −0.75 / −0.53 / −0.82 | grid −0.70 / −0.55 / −0.80 |

Training-end exact (512 × 3, n = 128; windowed 0.00 and full 0.98–1.00 in every run), seed 1 / seed 4: A10 0.99 / 0.99; A11 0.98 / 1.00; A12 0.97 / 0.98; A13 0.23 / 0.31; A14 0.41 / 0.95; A15 0.98 / 0.97; A1 0.98 / 0.97; A1b 0.98 / 0.98; A2 0.21 / 0.30; A4 0.97 / 0.74; A5 0.84 / 0.28; A6 0.95 / 0.56; A7 0.95 / 0.93; A8 0.97 / 0.96; I1noal 0.16 / 0.18; I1sup 0.17 / 0.23. Also `r11_E8_I1_s{0,1}` (E8: windowed 14.62 → 12.36 / 12.32, full 9.01; P69), `cpu_suite_i1.json` (the CPU must-pass checks hold; P69) and `diag_teacher_attention_I1_s{1,4}.json` (full attention marks facts against filler at AUC 0.95, the queried fact against other facts at 0.65; P70).

**Stage A2** (`a2/`, evaluations `a2/eval/e_a2_*`, Phase-0 ablations `eval/p0_*`; P81–P86). Recipe-level reading against current-code I1 (seeds 1, 2, 4), with run-to-run noise in the interval.

| Finding | Numbers | Register |
|---|---|---|
| I1 retrained (`a2_I1_*`): which seed fails is luck | grid 0.967 / 0.932 / **0.830** / 0.956 / 0.947 (seeds 1, 2, 3, 4, 4i); between-run SD 0.055 | P81 |
| Phase 0: A11 without its lexical key; A1b with its rank zeroed | ties (grid −0.001 / −0.002; rank zeroed: updates +0.11 on seed 1) | P82 |
| Gate diagnostic (`diag_gate_init_I1.json`) | untrained hysteresis gate latched in 64% / 67% of sequences uncalibrated, 5% / 33% with `init`, 17% / 9% with `seq` (natural / random filler); Schmitt similar; the point gate never saturates | P83 |
| Hysteresis and Schmitt gates | grid −0.25 / −0.26 (hyst init / seq), −0.85 / −0.30 (Schmitt) | P84 |
| A0, A1blin, A11a, A11k, Rptr and the Stage-A singles | all tie, \|Δ grid\| ≤ 0.04; no penalty (A0, A1b): updates −0.14 / −0.17, robustness +0.25 / +0.24; Rlearned −0.55, C6v −0.24 | P85 |
| C5r | grid −0.004, names +0.004, paraphrase +0.020 (ties); updates +0.085; 46,567 state floats against 906,727 | P86 |

Training-end exact (512 × 3, n = 128; windowed 0.00 everywhere): I1 0.98 / 0.98 / 0.90 / 0.98 / 0.98 (seeds 1, 2, 3, 4, 4i); Ghysti 0.53 / 0.64 / 0.80, Ghysts 0.53 / 0.62 / 0.75, Gschmitti 0.38 / 0.10 / 0.14, Gschmitts 0.86 / 0.83 / 0.77, Rlearned 0.74 / 0.32 / 0.27, C6v 0.49 / 0.84 / 0.84 (seeds 1, 2, 4); the other A2 arms 0.90–1.00.

**Tap sweep** (`taps/`, P87–P89). Recall (`t_I1_L<L>_s{1,4}`; tap 21 is the A2 I1 runs), grid on seed 1 / seed 4:

| Tap | 1 | 3 | 5 | 7 | 9 | 11–15 | 17 | 19 | 21 | 23 | 25 | 27 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Grid | 0.00 / 0.97 | 0.48 / 0.11 | 0.60 / 0.98 | **0.92 / 0.96** | 0.87 / 0.56 | 0.09–0.60 | **0.90 / 0.92** | 0.25 / 0.93 | **0.97 / 0.94** | **0.92 / 0.94** | **0.93 / 0.93** | 0.07 / 0.66 |

E8 perplexity, I1 / O(T) loop at the same tap (`t_E8_I1_L<L>`, `t_E8_loop_L<L>`; tap 21's I1 value is `r11_E8_I1`; windowed 14.62, full 9.01): tap 1 12.04 / 11.99; 3 11.46 / 11.56; 5 11.49 / 11.54; 7 11.55 / 11.65; 9 11.64 / 11.76; 11 11.73 / 11.86; 13 11.77 / 11.98; 15 11.85 / 12.08; 17 11.92 / 12.15; 19 12.14 / 12.42; 21 12.35 / 12.70; 23 12.54 / 12.95; 25 12.53 / 13.22; 27 13.43 / 12.96.

## Results and conclusions

- **Stage 0 (P59–P67):** at evaluation time the age penalty, not alignment, limits long range (P59, overturning P58's reading); every penalty form trades length against updates (P60); no update or order task has a full-attention ceiling (P61); compression is free at evaluation (P63, P64); ordinal time generalises in the toy (P66). Decisions: DEC10 (G0.8 read literally, so A1 runs; A12 runs), DEC11 (relative differences with intervals, updates against ground truth), DEC12 (RV4 §6 adopted: 10 seeds for finalists, arm order, A13–A15).
- **Stage A (P68–P76):** A15 is the only arm better or tied on every group on both seeds (P70). Most seed-4 gains are rescue of a failed I1 reference (P68). Dropping the age penalty costs updates (P73). Compression learned from scratch fails; fixed truncation is near neutral (P74). Name generalisation is unsolved (P75). Slots and offset alignment are each necessary within I1 (P69, closing RV4.E1). The memory beats full attention on paraphrase 3 and jitter (P76).
- **Stage A2 (P81–P86, DEC14):** no single change beats current-code I1 beyond run-to-run noise (P85); about 1 run in 5 fails (P81); the point gate is the best gate (P83, P84); A11's lexical key and A1b's rank add nothing (P82); C5r ties at 19× less state and helps updates (P86).
- **Tap sweep (P87–P89, DEC13):** recall is bimodal in depth (taps 7, 17, 21, 23, 25 work on both seeds); E8 is met at the same tap for taps 3–25, and tap 7 has much better perplexity than tap 21 (P88). Two evaluations void (P89).
- Backlog: **W14** (round 11) and **W17** (tap sweep) are recorded in the register as in progress / queued; their stages through A2 and the sweep are done. Phase 3 of DEC14 (the factorial) waited for Daniel's factor list (HANDOFF), and the 10-seed Stage B never ran. Round 12 (DEC15) moved to a training-free CA2 side channel on a new branch.

## Corrections and caveats

- **Stage A references are one code version older** than the arms (round-10 checkpoints), and I1 seed 4 had failed; Stage A2's retrained I1 replaces them (P68, P81). The NOTEBOOK's "Corrections to the session's interim readings" list three: A1b and A1 lose updates heavily ("no cell worse" was read before the update references existed); A11 has a worse cell (paraphrase 4 on seed 1); the seed-4 gains are mostly rescue.
- [`w1s_architectures.md`](w1s_architectures.md) and [`side_memory_summary.md`](side_memory_summary.md) are interim documents: the first quotes Stage-A seed-4 gains (e.g. "+0.36") that P68 and P85 later read as rescue, and "No cell is worse" lines for A1b and A12 that the update cells contradict.
- **The alignment underflow fix** (DEC12 note) applies to every round-11 training run; Stage-0 diagnostics used the old read, which changes round-10 checkpoints by at most 0.005.
- **P89:** `taps/eval/e_t_I1_L9_s1_nat2048p5.json` and `e_t_I1_L11_s4_nat2048p5.json` are void (the empty-store control scored 1 of 384, because the clock still perturbs h at early taps).
- **Inherited quirk** (A2 code review, Q1): I1's point gate fires a full-strength onset at position 0 in about 50–60% of sequences and holds that slot; it costs capacity, not accuracy.
- Compression results are on a 13-bit value (RV4.E11). The needle-in-filler task has since been ruled out as a test of the architecture (DEC21, 15 Nov 2026).
- Not affected by the bf16 problems B3/B4 (fixed 1 Nov 2026).

## Reviews

- `research/reviews/2026-11-04_side_memory/README.md` (RV4): review of the track through round 10; its §6 became DEC12.
- `research/reviews/2026-11-04_round11_code.md`: Stage-0 and Stage-A code, 16 findings, 14 confirmed and fixed, no causality leak.
- `research/reviews/2026-11-04_round11_rv4_code.md`: the DEC12 additions (paraphrase and repeated-digit cells, A13, A14, A15, the teacher diagnostic).
- `research/reviews/2026-11-05_round11_a2_code.md`: Stage-A2 code (gate track, pointer replay, `--w1s-align-stream`, `--init-from`, `analyse_round.py`), 16 findings, 6 major, all fixed with defaults bitwise identical.

## Files

- `r11_<arm>_s<seed>.json` / `.log`: Stage-A training runs; `r11_E8_I1_s{0,1}`: E8 runs; `cpu_suite_i1.json`; `diag_teacher_attention_I1_s{1,4}.json`.
- `stage0/`: Stage-0 gate outputs (`compat_`, `g01_`–`g08_`, `sel_`, `plan_`, `toy_keep`) and logs; `stage0/eval/` has more logs.
- `eval/`: Stage-A evaluations (`e11_r11_*`, 37 cells per run), I1 references (`e11ref_r10_I1_*`) and Phase-0 ablations (`p0_*`).
- `a2/`: Stage-A2 training runs (`a2_*`), the gate diagnostic and `fit_I1_s2.log`; `a2/eval/`: their evaluations (`e_a2_*`).
- `taps/`: tap-sweep training runs (`t_I1_L<L>_s<seed>`) and E8 runs (`t_E8_{I1,loop}_L<L>`); `taps/eval/`: their evaluations.
- `queueA/`: the GPU queue's `queue.status` (job start/end log) and per-job capture files, all empty (the real logs sit beside each JSON).
- `.pt` checkpoints (side-module `state_dict`s, e.g. `r11_A15_s1.pt`) are not committed; they exist only on geof. The fitted-code `W_z` files that C5r started from were in a session scratchpad (`init_from` paths in `a2_C5r_*.json`).

## Not determined from the records

- The checkpoint report that asked Daniel for Phase 3's factor list is referred to in the NOTEBOOK but is not in the repo, and no decision row records Phase 3 being cancelled; the register still lists W14 as "in progress" and W17 as "queued".
- The training-time values quoted in `w1s_architectures.md` (β's, ordinal-table norms, gate parameters) were read from uncommitted `.pt` files and cannot be checked from the repo.
