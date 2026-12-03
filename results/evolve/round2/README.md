# Round 2: context-bearing addresses (W1b)

2 Nov 2026. Source: `research/NOTEBOOK.md`, "Round 2: context-bearing addresses (W1b)"; register rows P13–P16 and backlog W1b, W1b.a–c.

**Question.** In round 1, W1 retrieved the whole code once its first digit was given, but with two stored codes digit 1 was a coin flip (P11): the address at the space after "is" is the same token in both facts. Can the address carry enough context for the queried name to select the start of the chain?

## Architecture

[`architecture/w1-side-memory.html`](architecture/w1-side-memory.html) ([`.svg`](architecture/w1-side-memory.svg)), copied forward from [round 1](../round1/architecture/w1-side-memory.html) with the changed parts outlined. Code: `experiments/evolve/w1_gdn.py` (W1b flags added in this round), via `experiments/evolve/run.py --candidate evolve.w1_gdn:W1Side`. Each arm is one change to W1:

- **W1b.a, gdn mode** (`--w1-addressing gdn --w1-heads 6`): GatedDeltaNet's own q/k/v with short causal convolutions and no explicit successor binding; 4,016,719 parameters.
- **W1b.b, context conv** (`--w1-ctx 4`): addresses from a learned causal depthwise conv over the last 4 positions' hidden states (rule E4 forbids token ids); values and gates from the current position. It starts as W1. 4,290,643 parameters. Variants: with DG keys (`--w1-addressing dg --w1-heads 4 --w1-key-expansion 4`, 3,750,987 parameters); with an even-average start (`--w1-ctx-init uniform`).
- **W1b.c, tap 21** (`--layer 21`) instead of 14; W1 otherwise unchanged (4,282,451 parameters).

## Setup (from the JSONs' `args`)

Qwen3-1.7B-Base, bf16 base with float32 side channels; block window 64 on all 28 layers; needle task, fixed layout (facts right after BOS, in order), 2 or 3 pairs (gap 490–502 / 479–502); seq 512, batch 8, 3,000 steps, lr 1e-3; tap 14 unless noted; seed 0 only; 128 evaluation sequences.

## Runs

Digit-1 loss / accuracy; digits 2–4 accuracy; exact. Chance for digit 1: ln 2 = 0.69 (2 pairs), ln 3 = 1.10 (3 pairs). Windowed control exact 0.000 and full attention exact 1.000 in every file.

| File | Arm | Pairs | Digit 1 | Digits 2–4 | Exact | Loss |
|---|---|---|---|---|---|---|
| `r2_w1_pairs3` | W1 reference | 3 | 1.201 / 0.406 | 0.914 / 0.938 / 0.922 | 0.305 | 0.390 |
| `r2_w1b_ctx4_pairs2` | context conv K = 4 | 2 | 0.739 / 0.516 | 0.984 / 0.961 / 0.969 | 0.453 | 0.198 |
| `r2_w1b_ctx4_pairs3` | context conv K = 4 | 3 | 1.220 / 0.430 | 0.914 / 0.945 / 0.906 | 0.320 | 0.387 |
| `r2_w1b_ctx4dg_pairs2` | context conv + DG keys | 2 | 0.804 / 0.461 | 0.984 / 0.953 / 1.000 | 0.422 | 0.200 |
| `r2_w1b_ctx4u_pairs2` | context conv, even-average start | 2 | 0.844 / 0.578 | 0.648 / 0.516 / 0.578 | 0.109 | 0.676 |
| `r2_w1b_ctx4u_pairs3` | context conv, even-average start | 3 | 1.899 / 0.336 | 0.227 / 0.188 / 0.266 | 0.000 | 1.636 |
| `r2_w1b_gdn_pairs2` | gdn mode | 2 | 0.803 / 0.484 | 0.062 / 0.125 / 0.070 | 0.000 | 1.543 |
| `r2_w1b_gdn_pairs3` | gdn mode | 3 | 1.335 / 0.453 | 0.164 / 0.148 / 0.062 | 0.000 | 1.641 |
| `r2_w1b_late21_pairs2` | tap 21 | 2 | 0.648 / 0.531 | 0.969 / 0.984 / 1.000 | 0.492 | 0.147 |
| `r2_w1b_late21_pairs3` | tap 21 | 3 | 0.973 / 0.477 | 0.906 / 0.984 / 0.969 | 0.359 | 0.245 |

The W1 two-pair reference is round 1's `g1_w1_tied_pairs2` (digit 1 0.742 / 0.570, exact 0.547).

## Results and conclusions

- **P13, Refuted for these variants at 3,000 steps.** No variant selects the start: digit-1 loss stays about ln(pairs) in every arm. The read at the space after "is" returns an even mix of the stored first digits.
- **P14** (as first recorded): explicit successor binding carries the chain after digit 1; gdn mode loses digits 2–4 as well. **Revised in round 3:** what carries the chain is the token shift, not explicit binding as such (see Corrections).
- **P15, Supported, weakly.** The later tap is the only small step: fastest learner (loss 0.19 by step 300) and slight selection with 3 pairs (digit 1 0.97 / 0.48, chance 0.33). At block 21 the space token carries more of the name.
- **P16, Refuted.** Starting the context conv as an even average blurs the successor addresses: the chain degrades and the start is still not selected.

## Corrections

- **B12** (found by review RV2): `gated_delta.py`'s `CausalConv1d` starts the short convolutions at the identity, so gdn mode (W1b.a) began with no token shift. P14 is confounded by this. Round 3 reran gdn mode with the key conv started on the previous token (`--w1-conv-init shift`) and at random (`r3_w1b_gdn_shift_pairs2`, `r3_w1b_gdn_random_pairs2`): with the shift start the chain is learned (digits 2–4 0.88 / 0.73 / 0.42), with a random start it is not.
- **RV2.F1** (review after this round): every W1b variant changed the write-side address, which cannot select the start; selection is read-side (a cue from the query span, or a goal field, L6).
- `results/README.md` describes this round as "in progress" (written when the first runs were under way); all ten runs have since completed and are recorded in the register.

## Files

- `r2_*.json` with matching `.log`: one per run (prefix `r2_` = round 2).
- `architecture/`: the copied-forward W1 page for this round.
- `.pt` checkpoints are not committed (git-ignored; on geof). Round 3's probe reads `r2_w1b_late21_pairs2.pt`.
- No standalone round summary exists elsewhere in the repo.
