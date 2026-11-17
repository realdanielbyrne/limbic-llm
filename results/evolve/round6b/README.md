# Round 6b: training on natural filler, and a write budget

2 Nov 2026. Source: `research/NOTEBOOK.md`, "Round 6b: training on natural filler, and a write budget"; register rows P33–P35. Round 6a (evaluation only) is in [`../round6/`](../round6/README.md).

**Question.** Round 6a found that W1i's learned write policy is tied to its training filler (P32: exact 0.09–0.45 on natural text). Daniel asked to run the proposed 6b test: train W1i on natural or mixed filler and evaluate on both kinds; mid-round he added "add a write-budget or sparsity constraint on events". Does the event detector learn "first digit of a fact" rather than "rare token", and does a budget make its events sparse and selective?

## Architecture

[`architecture/w1-side-memory.html`](architecture/w1-side-memory.html) ([`.svg`](architecture/w1-side-memory.svg)), copied forward from [round 6a](../round6/architecture/w1-side-memory.html). W1i (`experiments/evolve/w1i_events.py`, `W1iSide`, 3,373,149 parameters; the refractory and the budget add none). Outlined as changed this round:
- **Training filler** (`run.py --needle-mix p`, a share p of sequences use natural filler, the rest random): natural (WikiText-103 train, a 5M-character slice), a 50/50 mix, or random tokens (one budget control).
- **Event detector:** `--w1i-refractory 0.95` (λ of the recent-event trace, against 0.7) in one arm; `--w1i-budget 2 --w1i-budget-window 64` in two arms. Each write is scaled by clamp(1 − u_t/B, 0, 1), where u_t counts the detector's *attempted* events over the previous W tokens: structural, causal and fixed-size (a loss penalty would have needed a change to `pretrained_loop.py`).
- Evaluation: `eval_by_query.py --random-filler` was added so each model is scored on held-out natural (WikiText-103 test) and on random filler.

## Setup (from the JSONs' `args` and `candidate.args`)

Qwen3-1.7B-Base, bf16 base with float32 side channels; block window 64 on all 28 layers; scattered layout (`needle_scatter` 8); seq 512, batch 8, lr 1e-3, 6,000 steps, tap 21, 3 pairs; W1i 5 heads, d_head 64, τ 2/4/8, event bias −2, dense (tied) chain keys. Training text `wikitext103_train.txt` (max 5,000,000 characters) and evaluation text `wikitext103_test.txt` lived in a session scratchpad on geof, not in the repo. Evaluations: 3 codes, seq 512, 384 sequences per filler; windowed exact 0.000 and full attention 1.000 in all 12.

| Run | Seed | Filler (`needle_mix`) | Refractory λ | Budget |
|---|---|---|---|---|
| `r6b_nat_s0` | 0 | natural (1.0) | 0.7 | off |
| `r6b_nat_s1` | 1 | natural (1.0) | 0.7 | off |
| `r6b_mix_s0` | 0 | 50/50 (0.5) | 0.7 | off |
| `r6b_nat_refr95_s0` | 0 | natural (1.0) | 0.95 | off |
| `r6b_nat_budget2_s0` | 0 | natural (1.0) | 0.7 | 2 per 64 |
| `r6b_rand_budget2_s0` | 0 | random (no text file) | 0.7 | 2 per 64 |

## Runs

From `r6b_*.json` (final logged training loss, one batch of 8) and `e6b_r6b_*_{natural,random}.json`.

| Run | Seed | Train loss (final) | Natural: digit 1 / exact | Natural digit 1 by rank | Random: digit 1 / exact | Random digit 1 by rank | ε overall / first digits (natural) |
|---|---|---|---|---|---|---|---|
| `r6b_nat_s0` | 0 | 0.017 | 0.995 / 0.930 | 0.992 / 0.992 / 1.000 | 0.969 / 0.891 | 0.922 / 0.977 / 1.000 | 0.120 / 0.251 |
| `r6b_nat_s1` | 1 | 0.233 | 0.445 / 0.333 | 0.496 / 0.421 / 0.417 | 0.451 / 0.357 | 0.330 / 0.446 / 0.554 | 0.141 / 0.176 |
| `r6b_mix_s0` | 0 | 0.344 | 0.451 / 0.352 | 0.542 / 0.413 / 0.394 | 0.435 / 0.365 | 0.443 / 0.369 / 0.489 | 0.082 / 0.093 |
| `r6b_nat_refr95_s0` | 0 | 0.005 | 0.995 / 0.940 | 0.992 / 1.000 / 0.992 | 0.990 / 0.906 | 0.991 / 0.985 / 0.993 | 0.146 / 0.325 |
| `r6b_nat_budget2_s0` | 0 | 0.211 | 0.456 / 0.344 | 0.481 / 0.476 / 0.409 | 0.424 / 0.328 | 0.330 / 0.408 / 0.518 | 0.002 / 0.001 |
| `r6b_rand_budget2_s0` | 0 | 0.195 | 0.156 / 0.047 | 0.206 / 0.111 / 0.150 | 0.422 / 0.344 | 0.400 / 0.400 / 0.460 | 0.002 / 0.001 |

## Results and conclusions

- **P33, Supported when selection is learned (2 runs, seed 0).** Training on natural text fixes the filler problem: natural-trained seed 0 scores 0.93 exact on held-out natural filler (against 0.09 for the random-trained seed 0, P32) and keeps 0.89 on random filler. With refractory 0.95 it is the best W1i so far: 0.94 / 0.91, digit 1 0.99 on both. Its events stay selective on natural text (ε 0.15 overall, 0.33 at first digits).
- **P34, Refuted.** Natural seed 1 and the 50/50 mix did not make the late drop in 6,000 steps (final loss 0.23 / 0.34 against 0.005–0.02 for the runs that did). 2 of 4 natural-type runs learned selection; mixing filler did not make it easier. Learnability is still the bottleneck.
- **P35, Refuted as built.** The write budget kills the mechanism: at initialisation the detector fires at about 0.12 per token (about 8 per 64, against B = 2), every write is starved from step 0, the gradient switches the detector off (ε ≈ 0.002), and selection is never learned on either filler. The random-filler budget run fails the same way, so the budget, not the filler, causes it. A budget must start above the initial firing density (or be annealed), or the detector must start sparse. The longer refractory, a softer rationing, helped instead.
- Proposed next (notebook): a budget that does not bind at initialisation (bias about −5), and a learnability study over seeds with refractory 0.95, which became round 7.

## Corrections and later context

- No B-row or bracketed notebook correction applies to round 6b; `results/README.md` has no round-6b entries (no file superseded or pre-bf16-fix).
- Round 7 made `r6b_nat_refr95_s0` the recipe (seed 0 of P36) and found it learns selection on 1 of 5 seeds. The round-10 panel later found the refractory trace too weak: after a sharp first-digit event it still passes 0.36–0.57 at digits 2–4 (unreproduced panel check, notebook 3 Nov).

## Files

- `r6b_*.json` with `.log`: the six training runs (`run.py`, curves, final scores, `candidate`, `needle_scatter`, `needle_mix`).
- `e6b_r6b_*_{natural,random}.json`: held-out evaluations by `eval_by_query.py`; their logs are in `eval/`.
- `queue.pending`, `queue.pending.lock`, `queue.status` (here and in `eval/`): queue files, git-ignored.
- `r6b_*.pt`: trained side channels, git-ignored, on geof only.
- `architecture/`: the copied-forward W1 page for this round.
- No standalone summary of this round exists elsewhere in the repo.
