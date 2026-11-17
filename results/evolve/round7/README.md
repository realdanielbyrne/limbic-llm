# Round 7: is the best recipe reliable?

2 Nov 2026 (runs), with an analysis of the saved checkpoints added 3 Nov. Source: `research/NOTEBOOK.md`, "Round 7: is the best recipe reliable?"; register rows P36–P38 and DEC2.

**Question.** Daniel: "Start next round. What will define done so we can move on to other experiments?" The answer became DEC2 (`research/evolution_protocol.md` §6): one recipe must reach (1) reliability, ≥ 4 of 5 seeds learn selection in 6,000 steps; (2) robustness, ≥ 0.85 exact on natural and random filler at 512–2048 tokens and 1–5 codes; (3) the must-pass checks; (4) the write-up. Stop rule: two rounds with no recipe reaching reliability close the track. Round 7 tests criterion 1 on round 6b's best recipe, plus two levers aimed at the late drop.

## Architecture

[`architecture/w1-side-memory.html`](architecture/w1-side-memory.html) ([`.svg`](architecture/w1-side-memory.svg)), copied forward from [round 6b](../round6b/architecture/w1-side-memory.html). **No new part.** The recipe is W1i (`experiments/evolve/w1i_events.py`, 3,373,149 parameters) trained on natural filler with refractory 0.95 (P33). Outlined: the event detector, varied in two arms:
- `--w1i-event-bias -5`: a detector that starts sparse (σ(−5) ≈ 0.007, about 0.43 events per 64 tokens);
- the same plus `--w1i-budget 2 --w1i-budget-window 64`, which at that bias does not bind at initialisation (unlike P35).

## Setup (from the JSONs' `args` and `candidate.args`)

Qwen3-1.7B-Base, bf16 base with float32 side channels; block window 64 on all 28 layers; scattered layout (8); seq 512, batch 8, 6,000 steps, tap 21, 3 pairs; natural training filler (WikiText-103 train, 5M characters, `needle_mix` 1.0); refractory 0.95; lr 1e-3 except `r7_rec_s1_lr2e3` (2e-3); event bias −2 except the two `bias5` runs (−5). Evaluations: 3 codes, seq 512, 384 sequences per filler (held-out WikiText-103 test, and random); windowed exact 0.000 and full attention 1.000 in all 14.

## Runs

From `r7_*.json` (final logged training loss, one batch of 8) and `e7_r7_*_{natural,random}.json`. Seed 0 of the recipe is round 6b's `r6b_nat_refr95_s0` (natural 0.995 / 0.940, random 0.990 / 0.906).

| Run | Seed | Train loss (final) | Natural: digit 1 / exact | Natural digit 1 by rank | Random: digit 1 / exact | Random digit 1 by rank | ε overall / first digits (natural) |
|---|---|---|---|---|---|---|---|
| `r7_rec_s1` | 1 | 0.255 | 0.406 / 0.310 | 0.443 / 0.373 / 0.402 | 0.448 / 0.344 | 0.330 / 0.446 / 0.547 | 0.160 / 0.113 |
| `r7_rec_s2` | 2 | 0.635 | 0.453 / 0.333 | 0.489 / 0.421 / 0.449 | 0.430 / 0.310 | 0.348 / 0.346 / 0.576 | 0.078 / 0.166 |
| `r7_rec_s3` | 3 | 0.213 | 0.451 / 0.336 | 0.511 / 0.421 / 0.417 | 0.461 / 0.367 | 0.409 / 0.408 / 0.554 | 0.132 / 0.206 |
| `r7_rec_s4` | 4 | 0.299 | 0.422 / 0.315 | 0.466 / 0.357 / 0.441 | 0.435 / 0.320 | 0.304 / 0.369 / 0.604 | 0.143 / 0.161 |
| `r7_rec_s1_lr2e3` | 1 | 0.310 | 0.435 / 0.331 | 0.450 / 0.405 / 0.449 | 0.435 / 0.297 | 0.357 / 0.469 / 0.468 | 0.123 / 0.084 |
| `r7_rec_bias5_s0` | 0 | 0.260 | 0.443 / 0.346 | 0.496 / 0.373 / 0.457 | 0.440 / 0.341 | 0.357 / 0.408 / 0.540 | 0.084 / 0.036 |
| `r7_rec_bias5_budget2_s0` | 0 | 0.224 | 0.461 / 0.359 | 0.504 / 0.421 / 0.457 | 0.440 / 0.307 | 0.348 / 0.362 / 0.590 | 0.004 / 0.026 |

## Results and conclusions

- **P36, Refuted: 1 of 5.** Seeds 1–4 of the recipe made no late drop (final loss 0.21–0.64; digit 1 0.41–0.45 natural, 0.43–0.46 random; chance 0.33). Every failing seed learns the chain (digits 2–4) but stays near chance on choosing the start. DEC2 needs ≥ 4.
- **P37, Not supported.** Learning rate 2e-3 on seed 1 did not help (digit 1 0.43 / 0.43).
- **P38, Refuted.** A detector that starts sparse (bias −5) gets too little gradient to find the events, even on seed 0, which learns at bias −2 (digit 1 0.44, ε 0.08–0.10). With the budget added: digit 1 0.44–0.46, ε 0.004. The budget is moot when the events never form.
- Across all W1i runs at 6,000 steps, selection was learned in 5 of 13, almost all from seed 0: an optimisation barrier most initialisations do not cross in this budget.
- **DEC2 status:** the first round under DEC2 to miss criterion 1; one more round was allowed. Proposed round 8: a curriculum (backlog W10) and 12,000 steps on failing seeds (the latter was not run; round 8 ran W1j, the curriculum, and both).
- **Plateau analysis (3 Nov, notebook):** the failing runs end at 0.21–0.30 training loss, about ln 3 / 5 = 0.22, the "everything but which code" plateau; their goal read weight σ(g) stays at 0.46–0.49 (init 0.5); their events are not concentrated at first digits (0.7–2.1× against 1.6–5.8× in learning runs); the event bias never moved (−1.95 to −1.98). The notebook reads this as three parts (events, a salient context key, the read weight) that must co-adapt. The notebook also discusses whether the task is too hard for people (Miller 1956; Peterson & Peterson 1959) and concludes the difficulty is discovering the write policy, not the memory demand.

## Corrections and later context

- The plateau analysis has no evidence file in the repo (it was computed from the saved `.pt` checkpoints). The round-10 design panel (notebook, 3 Nov; unreproduced panel checks) revised it to two parts: the goal read weight is not a barrier (σ(g) 0.44–0.50 in passing and failing seeds alike); the events and the context key are.
- RV4.E4 (open): a 4-of-5-seed bar cannot separate recipes (3/5 has a 95% interval of 0.15–0.95), which applies to the DEC2 readings of P36 onward.
- No B-row applies; `results/README.md` has no round-7 entries.

## Files

- `r7_*.json` with `.log`: the seven training runs.
- `e7_r7_*_{natural,random}.json`: held-out evaluations by `eval_by_query.py`; logs in `eval/`.
- `queue.*` (here and in `eval/`): queue files, git-ignored.
- `r7_*.pt`: trained side channels, git-ignored, on geof only.
- `architecture/`: the copied-forward W1 page for this round.
- No standalone summary of this round exists elsewhere in the repo.
