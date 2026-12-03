# Round 4: the 3-code failure diagnosed, and an event-gated goal field (W1i)

2 Nov 2026. Source: `research/NOTEBOOK.md`, "Round 4: the 3-code failure diagnosed, and an event-gated goal field (W1i)"; register rows P21–P23, P18–P19 (corrected); review RV3 (`research/reviews/2026-11-02_round4_code_review.md`).

**Question.** Daniel's direction: diagnose W1g's 3-code failure first, explore event-gated writes (never tried) in parallel, and do not re-run W1g's 2-code win. Can a goal field written rarely, at learned events, under a context key in which the name is salient (Samsonovich & Ascoli's design point), choose the start of a stored chain by content?

## Architecture

[`architecture/w1-side-memory.html`](architecture/w1-side-memory.html) ([`.svg`](architecture/w1-side-memory.svg)), copied forward from [round 3](../round3/architecture/w1-side-memory.html) with the changed parts outlined. Code: `experiments/evolve/w1i_events.py` (`EventLoop`, `W1iSide`), run with `--candidate evolve.w1i_events:W1iSide`; tests `tests/test_evolve_w1i.py`; task `ScatterNeedleTask` in `experiments/evolve/run.py` (`--needle-scatter 8`); analysis `experiments/evolve/diag_goal.py` and `eval_by_query.py`.

**W1i** = W1's chain store S (5 heads, dense successor-bound addresses, unchanged) plus a goal field G:
- **Keys:** a drifting temporal context cₜ = norm(Σ ρₕ^{t−s} bₛ) over unnormalised key features bₛ = W_c xₛ, whose magnitude acts as learned salience; ρₕ learned, initial τ 2, 4, 8 cycled over the 5 heads.
- **Writes:** only at learned events, εₜ = eₜ(1 − rₜ₋₁): an event detector eₜ = σ(wₑ·xₜ + bₑ) (bₑ = −2) and a refractory trace r with λ = 0.7. No decay (α ≈ 1 at init).
- **Read and write:** G is read with the current context cₜ and written with the previous one cₜ₋₁ (hindsight); its read is weighted by σ(g) and added to S's.
- 3,383,394 parameters as first run; 3,373,149 after the RV3 fix removed G's unused β gate (the tap-14 run already has the smaller count).

A toy check set the design: writing only at each fact's first digit, with a salient name, selects the first, middle and last of 3 facts; writing at every token always returns the last (now a unit test).

## Setup (from the JSONs' `args`)

Qwen3-1.7B-Base, bf16 base with float32 side channels; block window 64 on all 28 layers; needle task with 3 pairs, **scattered** (`--needle-scatter 8`: facts at random positions with filler before, between and after them, gaps 269–502 tokens, fact order kept) or fixed layout; seq 512, batch 8, 3,000 steps, lr 1e-3; tap 21 unless noted; seed 0 only; 128 evaluation sequences, plus 384 fresh sequences in the `.by_query.json` files (accuracy by queried rank, first / middle / last).

`diag_goal.py` (no training): the round-3 checkpoints `r3_w1g_t21_pairs2.pt` and `r3_w1g_t21_pairs3.pt`, evaluated on 2- and 3-pair data, n = 256.

## Runs

Digit-1 loss / accuracy; exact. Windowed control exact 0.000 in every file; full attention 0.992 (scattered) or 1.000 (fixed, and the tap-14 scattered file).

| File | Arm | Layout | Tap | Digit 1 | Exact | Digit 1 by rank | Exact by rank |
|---|---|---|---|---|---|---|---|
| `r4_w1i_t21_pairs3_scatter` (+ `.by_query`) | W1i | scattered | 21 | 0.109 / 0.984 | 0.883 | 0.991 / 0.992 / 1.000 | 0.757 / 0.915 / 0.978 |
| `r4_w1i_t21_pairs3` (+ `.by_query`) | W1i | fixed | 21 | 0.226 / 0.906 | 0.766 | 0.937 / 0.938 / 0.961 | 0.740 / 0.754 / 0.835 |
| `r4_w1i_t14_pairs3_scatter` | W1i | scattered | 14 | 1.324 / 0.445 | 0.344 | — | — |
| `r4_w1g_t21_pairs3_scatter` | W1g (round 3) | scattered | 21 | 0.966 / 0.469 | 0.383 | — | — |
| `r4_nogoal_t21_pairs3_scatter` | no start store | scattered | 21 | 0.971 / 0.531 | 0.445 | — | — |

Learned events (`r4_w1i_t21_pairs3_scatter.by_query.json`): mean write strength ε 0.040 over all tokens (0.12 at initialisation) and 0.232 at the facts' first digits, about 6× enriched. Fixed layout: ε 0.041 over all tokens.

`diag_goal.json`, digit-1 accuracy by queried fact (first / middle / last) on 3-pair data: the 2-pair W1g model 1.000 / 0.083 / 0.920; the 3-pair W1g model 0.488 / 0.345 / 0.477.

## Results and conclusions

- **P18 and P19, corrected.** W1g's 2-pair "win" was a positional shortcut: it retrieves the first and the last fact only, which covers every 2-pair query on the fixed layout. The middle of 3 facts is in neither store.
- On the scattered task W1g's start store and the baseline without one are both near chance (digit 1 0.97 / 0.47 and 0.97 / 0.53).
- **P21, Supported** (here, seed 0 at 3,000 steps): W1i selects the queried code by content. Digit 1 is 0.99–1.00 at every rank, so the middle fact is retrieved and no first/last shortcut is at work.
- **P22, Supported:** the selection also holds on the fixed layout (0.94–0.96 digit 1 at every rank).
- **P23, Not at 3,000 steps:** tap 14 fails (exact 0.34), with the training loss still falling (0.48). Every start-selection mechanism so far needs block 21, where the name is most decodable (P17).
- The remaining error is in the chain: exact falls with distance (0.757 for the farthest fact against 0.978 for the nearest). Round 5 showed this is interference, not decay (P24).

## Corrections

- **RV3** (two reviewers, adversarially verified; no leak found; all findings fixed in commit `672406d`): a wiring test through W1i's real `_read` (w1i-1); G's unused β gate removed (w1i-2, hence the parameter change); honest docstrings: the events are not sparse at initialisation (w1i-3) and scattering keeps rank (F1); facts kept inside one window block (F2); `--text-file` filler supported (F4); the diagnostic's cosine-based attribution is unreliable (F3).
- **F2:** the scattered runs here started before the block fix, so about 4% of their facts straddled a window block, which makes the task slightly harder. The round-5 seed reruns used the fixed version.
- **F1:** fact order is kept, so rank still tells how far each fact is from the query. Any 2-pair scattered result needs per-rank reading; with 3 pairs a first-plus-last memory cannot retrieve the middle fact.
- **Later:** P21 was replicated across seeds only with a 6,000-step schedule (round 5, P25). P23 became "partly" at 6,000 steps (round 5).
- No round-4 files are listed as superseded or pre-bf16-fix in `results/README.md`.

## Files

- `r4_*.json` with matching `.log`: one per training run. `*.by_query.json`: `eval_by_query.py` output (accuracy and ε by queried rank, n = 384), no log.
- `diag_goal.json` / `.log`: the W1g diagnostic.
- `architecture/`: the copied-forward W1 page for this round.
- `.pt` checkpoints are not committed (git-ignored; on geof). Round 5's gap check reads the seed-0 W1i checkpoint (`r4_w1i_t21_pairs3_scatter.pt`).
- No standalone round summary exists elsewhere in the repo.
