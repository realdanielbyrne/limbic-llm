# Round 3: is W1 really CA3? The probe, the start store (W1g) and CA3 settling (W1h)

2 Nov 2026. Source: `research/NOTEBOOK.md`, "Round 3: is W1 really CA3? The probe, the start store (W1g) and CA3 settling (W1h)"; register rows P17–P20, P14 (revised), B12, B16; review RV2 (`research/reviews/2026-11-02_literature/`), which re-planned the round.

**Question.** Rounds 1–2 left the chain working and start selection failing: with 2–3 stored codes W1 picks the first digit at chance. Daniel also challenged the CA3 label (recorded as B16): W1 has CA3's storage rule but none of its dynamics. The order agreed after RV2 was: diagnose first (is the queried name even present at the start cue?), then a separate start store with its own keys (option 2, W1g), then CA3 settling on top (option 3, W1h).

## Architecture

[`architecture/w1-side-memory.html`](architecture/w1-side-memory.html) ([`.svg`](architecture/w1-side-memory.svg)), copied forward from [round 2](../round2/architecture/w1-side-memory.html) with the changed parts outlined. Code: `experiments/evolve/w1g_goal.py` (`StartLoop`, `W1gSide`), run with `--candidate evolve.w1g_goal:W1gSide`; tests `tests/test_evolve_w1g.py`; diagnostic `experiments/evolve/probe_cue.py`.

- **W1g (start store).** W1's chain store S (5 heads, dense successor-bound addresses) plus a second successor store G with its own dentate-gyrus key projection: 2× expansion (128-d per head), then 5% k-WTA, so it forms conjunctive codes. G shares S's values and output path, has its own decay and write gates, and its read is weighted by a learned σ(g) (0.5 at init) and added to S's. 4,028,504 parameters.
- **W1h (CA3 settling, `--w1g-settle 3`).** G's read cue is first settled in an autoassociative store A of earlier cues: x^{k+1} = norm(kWTA(g·A x^k + γ·bₜ)), K = 3, recurrent gain g starting at 4, k-WTA 5%. 4,028,506 parameters.
- **No-goal ablation** (`--w1g-no-goal`): S only, with W1g's 5 heads.
- **B12 control:** W1's gdn mode (round-2 arm W1b.a) with the key conv started on the previous token (`--w1-conv-init shift`) or at random (`--w1-conv-init random`).

Two designs were rejected in unit tests before any GPU run: a goal store keyed by drifting temporal context and written at every token (consecutive near-identical keys overwrite each other; 47% of the read was the current token's own value), and a start store with a linear key projection (the shared "space" component lets the later fact overwrite the earlier; margin −0.19, against +0.39 for DG codes over 8 random projections).

## Setup (from the JSONs' `args`)

Qwen3-1.7B-Base, bf16 base with float32 side channels; block window 64 on all 28 layers; needle task, fixed layout, 1, 2 or 3 pairs; seq 512, batch 8, 3,000 steps, lr 1e-3; taps 14 and 21; seed 0 only; 128 evaluation sequences.

`probe_cue.py` (no training): logistic probe for which name (chance 0.04) on the frozen windowed model at blocks 14 and 21, 2 and 3 pairs, n = 2,048; plus the cosine between W1's trained addresses at the facts' space tokens, from the checkpoints `round1/g1_w1_tied_pairs2.pt` (block 14) and `round2/r2_w1b_late21_pairs2.pt` (block 21).

## Runs

Digit-1 loss / accuracy; digits 2–4 accuracy; exact. Windowed control exact 0.000 and full attention exact 1.000 in every file.

| File | Arm | Tap | Pairs | Digit 1 | Digits 2–4 | Exact |
|---|---|---|---|---|---|---|
| `r3_w1b_gdn_shift_pairs2` | gdn mode, key conv on previous token | 14 | 2 | 0.810 / 0.484 | 0.875 / 0.727 / 0.422 | 0.133 |
| `r3_w1b_gdn_random_pairs2` | gdn mode, random conv init | 14 | 2 | 0.708 / 0.555 | 0.148 / 0.133 / 0.062 | 0.000 |
| `r3_w1g_nogoal_t14_pairs2` | no-goal ablation | 14 | 2 | 0.892 / 0.461 | 0.977 / 0.984 / 0.977 | 0.422 |
| `r3_w1g_t14_pairs1` | W1g | 14 | 1 | 0.000 / 1.000 | 1.000 × 3 | 1.000 |
| `r3_w1g_t14_pairs2` | W1g | 14 | 2 | 0.855 / 0.477 | 0.977 / 0.969 / 0.984 | 0.430 |
| `r3_w1g_t14_pairs3` | W1g | 14 | 3 | 1.374 / 0.383 | 0.820 / 0.906 / 0.859 | 0.203 |
| `r3_w1g_t21_pairs2` | W1g | 21 | 2 | 0.002 / 1.000 | 1.000 / 0.984 / 1.000 | 0.984 |
| `r3_w1g_t21_pairs3` | W1g | 21 | 3 | 1.004 / 0.375 | 0.914 / 0.977 / 0.930 | 0.281 |
| `r3_w1h_t14_pairs2` | W1h | 14 | 2 | 0.790 / 0.523 | 0.984 / 0.961 / 0.977 | 0.484 |
| `r3_w1h_t14_pairs3` | W1h | 14 | 3 | 1.260 / 0.406 | 0.859 / 0.930 / 0.836 | 0.242 |
| `r3_w1h_t21_pairs2` | W1h | 21 | 2 | 0.661 / 0.492 | 0.969 / 0.969 / 0.992 | 0.453 |
| `r3_w1h_t21_pairs3` | W1h | 21 | 3 | 1.004 / 0.367 | 0.906 / 0.969 / 0.977 | 0.273 |

`probe_cue.json`:

| | Block 14, 2 / 3 pairs | Block 21, 2 / 3 pairs |
|---|---|---|
| Probe for the name at the query's space token | 0.956 / 0.946 | 0.983 / 0.995 |
| Probe at the facts' space tokens | 1.000 / 1.000 | 0.996 / 0.998 |
| Probe at the query's name token | 1.000 / 1.000 | 1.000 / 1.000 |
| W1 addresses: mean cosine between the facts | 0.785 / 0.785 | 0.880 / 0.880 |
| W1 query address nearest the queried fact (chance 0.50 / 0.33) | 0.506 / 0.340 | 0.506 / 0.340 |

## Results and conclusions

- **P17, Supported.** The queried name is linearly decodable at the start cue (0.95–1.00), but W1's trained addresses there collapse across facts and the query address picks the queried fact at chance. The start-selection failure is a key-projection problem, not missing information.
- **P14, Revised.** With the key conv started on the previous token, gdn mode learns the chain (still improving at 3,000 steps); with a random start it does not. The token shift carries the chain; explicit binding learns it faster.
- **P18** (as first recorded): a DG-keyed start store selects the queried code at tap 21 with 2 pairs (exact 0.984, digit 1 0.002 / 1.00), but not at tap 14 (no better than the no-goal ablation). **Refuted as selection in round 4** (see Corrections).
- **P19, Refuted at 3,000 steps.** W1g does not extend to 3 pairs (training loss plateaus near 0.25 from step 900).
- **P20, Refuted as built.** CA3 settling undoes W1g's 2-pair result and helps nowhere. Likely cause: A holds every earlier cue, including the query's own "<name> is", so the cue settles onto the query rather than the stored fact.
- **B16, Corrected.** W1 is a linear fast-weight sequence store, not a model of CA3; the CA3 dynamics were tried here as W1h.

## Corrections

- **P18 and P19, corrected in round 4** (`results/evolve/round4/diag_goal.json`): the 2-pair W1g model retrieves the *first* and *last* fact only. On 3-pair data its digit-1 accuracy by queried fact is 1.00 / 0.08 / 0.92 (first / middle / last). With 2 pairs, first + last covers every query: a positional shortcut of the fixed layout, not content addressing. The 3-pair-trained model shows no structure (0.49 / 0.35 / 0.48). Review RV3.F3: the diagnostic's cosine-based attribution of which store returns which fact is unreliable; the conclusion rests on the accuracy by queried fact.
- No round-3 files are listed as superseded or pre-bf16-fix in `results/README.md`.

## Files

- `r3_*.json` with matching `.log`: one per training run.
- `probe_cue.json` / `.log`: the probe (no training).
- `architecture/`: the copied-forward W1 page for this round.
- `.pt` checkpoints are not committed (git-ignored; on geof). Round 4's `diag_goal.py` reads `r3_w1g_t21_pairs2.pt` and `r3_w1g_t21_pairs3.pt`.
- No standalone round summary exists elsewhere in the repo.
