# Round 9: the track reopens for two rounds (DEC3), curriculum schedules

3 Nov 2026 (plan and runs; checkpoint the same day). Source: `research/NOTEBOOK.md`, "Round 9: the track reopens for two rounds (DEC3), curriculum schedules" and "Round 9 checkpoint: curriculum schedules"; register rows P46–P48, DEC3, DEC4, DEC5; backlog W12.

**Question.** Daniel: "I say go 2 more rounds before giving up if you think we are close" (DEC3; DEC2's criteria unchanged, including the 6,000-step limit). The curriculum had raised reliability from 1 of 5 (P36) to 3 of 5 (P40). The round-8 curves showed the 1-code stage is solved by step 1,200 in every seed, the loss jumps at each switch to 2 codes, the seeds that solve the 2-code stage pass, and seeds 1 and 2 never leave the 2-code plateau (0.17–0.34; ln 2 / 5 = 0.14). So the 2-code stage is where selection is learned. Round 9 asks whether a different schedule gets 4 of 5 seeds through it.

## Architecture

[`architecture/w1-side-memory.html`](architecture/w1-side-memory.html) ([`.svg`](architecture/w1-side-memory.svg)), copied forward from [round 8](../round8/architecture/w1-side-memory.html). W1i only (`experiments/evolve/w1i_events.py`, 3,373,149 parameters): round 8's CA1 comparator (W1j) is dropped, and there is no novelty arm (P42). The one outlined change is the **training curriculum** (`run.py --needle-curriculum`):

| Arm | `--needle-curriculum` | Steps at 1 / 2 / 3 codes | Question |
|---|---|---|---|
| `long2` | `1:1500,2:3000` | 1,500 / 3,000 / 1,500 | Does more time on 2 codes let more seeds solve it? |
| `no1` | `2:3000` | 0 / 3,000 / 3,000 | Is the 1-code stage needed, or does its passkey solution have to be unlearned? |
| `short1` | `1:1000,2:2000` | 1,000 / 2,000 / 3,000 | A shorter 1-code stage, more 2-code time, the full 3-code time |
| baseline (round 8, P40) | `1:1500,2:1500` | 1,500 / 1,500 / 3,000 | — |

Round 9's page is the last W1 page; round 10 replaces the superposed store with a new architecture, W1s ([`../round10/architecture/w1s-slot-memory.html`](../round10/architecture/w1s-slot-memory.html)).

## Setup (from the JSONs' `args` and `candidate.args`)

Qwen3-1.7B-Base, bf16 base with float32 side channels; block window 64 on all 28 layers; scattered layout (8); seq 512, batch 8, lr 1e-3, 6,000 steps, tap 21; natural training filler (WikiText-103 train, 5M characters); refractory 0.95, event bias −2, no budget; seeds 0–3 (seed 4 not run, see below). Evaluations: 3 codes, seq 512, 384 sequences per filler (held-out WikiText-103 test, and random); windowed exact 0.000 and full attention 1.000 in all 24. Pass: digit 1 ≥ 0.95 at every queried rank on both fillers.

## Runs

From `r9_*.json` (final logged training loss, one batch of 8) and `e9_r9_*_{natural,random}.json`.

| Run | Seed | Train loss (final) | Natural: digit 1 / exact | Natural digit 1 by rank | Random: digit 1 / exact | Random digit 1 by rank | ε overall / first digits (natural) |
|---|---|---|---|---|---|---|---|
| `r9_long2_s0` | 0 | 0.169 | 0.987 / 0.831 | 0.985 / 1.000 / 0.976 | 0.971 / 0.836 | 0.965 / 0.954 / 0.993 | 0.097 / 0.280 |
| `r9_long2_s1` | 1 | 0.276 | 0.427 / 0.339 | 0.389 / 0.429 / 0.465 | 0.438 / 0.344 | 0.296 / 0.446 / 0.547 | 0.114 / 0.158 |
| `r9_long2_s2` | 2 | 0.239 | 0.393 / 0.315 | 0.351 / 0.381 / 0.449 | 0.440 / 0.328 | 0.235 / 0.454 / 0.597 | 0.161 / 0.123 |
| `r9_long2_s3` | 3 | 0.017 | 0.961 / 0.805 | 0.962 / 0.968 / 0.953 | 0.914 / 0.771 | 0.922 / 0.900 / 0.921 | 0.107 / 0.211 |
| `r9_no1_s0` | 0 | 0.243 | 0.430 / 0.341 | 0.481 / 0.429 / 0.378 | 0.419 / 0.331 | 0.270 / 0.385 / 0.576 | 0.124 / 0.083 |
| `r9_no1_s1` | 1 | 0.413 | 0.432 / 0.323 | 0.489 / 0.381 / 0.425 | 0.435 / 0.326 | 0.365 / 0.454 / 0.475 | 0.116 / 0.087 |
| `r9_no1_s2` | 2 | 0.057 | 1.000 / 0.849 | 1.000 / 1.000 / 1.000 | 1.000 / 0.878 | 1.000 / 1.000 / 1.000 | 0.105 / 0.201 |
| `r9_no1_s3` | 3 | 0.012 | 0.997 / 0.857 | 1.000 / 1.000 / 0.992 | 0.992 / 0.839 | 0.983 / 0.992 / 1.000 | 0.060 / 0.192 |
| `r9_short1_s0` | 0 | 0.001 | 0.997 / 0.857 | 0.992 / 1.000 / 1.000 | 0.992 / 0.875 | 0.991 / 0.992 / 0.993 | 0.119 / 0.335 |
| `r9_short1_s1` | 1 | 0.347 | 0.430 / 0.310 | 0.382 / 0.452 / 0.457 | 0.396 / 0.310 | 0.278 / 0.362 / 0.525 | 0.162 / 0.100 |
| `r9_short1_s2` | 2 | 0.230 | 0.453 / 0.357 | 0.466 / 0.381 / 0.512 | 0.401 / 0.310 | 0.270 / 0.385 / 0.525 | 0.132 / 0.282 |
| `r9_short1_s3` | 3 | 0.284 | 0.424 / 0.331 | 0.435 / 0.365 / 0.472 | 0.456 / 0.344 | 0.374 / 0.438 / 0.540 | 0.136 / 0.187 |

Per seed, with round 8's schedule (pass = ✓; exact natural / random):

| Seed | `long2` | `no1` | `short1` | Round 8 `1:1500,2:1500` (P40) |
|---|---|---|---|---|
| 0 | ✓ 0.83 / 0.84 | ✗ | ✓ 0.86 / 0.88 | ✓ |
| 1 | ✗ | ✗ | ✗ | ✗ |
| 2 | ✗ | ✓ 0.85 / 0.88 | ✗ | ✗ |
| 3 | partial: digit 1 0.95–0.97 natural, 0.90–0.92 random | ✓ 0.86 / 0.84 | ✗ | ✓ |
| 4 | not run | not run | not run | ✓ |

## Results and conclusions

- **P46, Refuted (at most 2 of 5).** `long2`: 1 of 4 learned (seed 0); seed 3 partly.
- **P47, Refuted (at most 3 of 5).** `no1`: 2 of 4 (seeds 2 and 3). Seed 0, which learned under every other recipe, did not; seed 2, which failed every other recipe, did.
- **P48, Refuted (at most 2 of 5).** `short1`: 1 of 4 (seed 0).
- **No schedule reaches DEC2's 4 of 5.** Across the four schedules, 6 passes in 16 runs on seeds 0–3. Schedules reshuffle *which* seeds learn rather than how many; seed 1 has never learned under any recipe since round 7. Exact when learned is 0.83–0.88; three passing runs reach ≥ 0.85 on both fillers at 512 tokens with 3 codes.
- This is the first round under DEC3 to miss criterion 1. Under DEC4, round 10 moves to new mechanisms (W1s, episodic slots).

## Decisions and diagnoses during the round (3 Nov)

- **DEC3, Approved:** two more rounds (9 and 10) under DEC2's unchanged criteria.
- **DEC4, Approved:** DEC3's limit applies to iterating the W1i line; new mechanisms (a meaning-based trigger, an integrate-and-fire gate, episodic slots, reinstatement) are new territory. Daniel: "We can go past 10 since we are delving into new territory."
- **DEC5, Rejected:** admitting a frozen direction fit on labelled declarative statements (P44) as a "cortical relevance prior". Daniel: "frozen direction doesn't help, and isn't a good model." P44–P45 stand as diagnosis only.
- **Design panel `meaning-trigger-design` (unreproduced panel checks; not register rows):** the remaining barrier is the goal key rather than the trigger (fact keys of failing heads have cosine 0.84–0.99; with oracle events at W1i's initialisation selection stays at chance); every head that learned selection had τ ≈ 2; the refractory trace is too weak. It also found B17. The checkpoint reads round 9's result through that diagnosis: the schedule does not address the key collision at initialisation.

## Corrections and later context

- **Trimmed run set.** After 10 of 15 runs each arm already had two seeds on the plateau (judged from training loss); Daniel: "trim". The two seed-4 runs in flight (`r9_long2_s4`, `r9_no1_s4`) were stopped (rc 143 in `queue.status`; partial logs not committed) and the third (`r9_short1_s4`) never started. The register rows say "seeds 0–3 (seed 4 cut)".
- **B17 (open)** concerns round 8's W1j evaluations, not round 9 (round 9 is W1i only).
- **B18** corrects the round-10 merit-test notebook entry, written after this round's checkpoint; it does not touch round-9 results.
- RV4.E4 (open): the 4-of-5 bar cannot separate recipes (3/5 has a 95% interval of 0.15–0.95).
- `results/README.md` has no round-9 entries (no file superseded or pre-bf16-fix).

## Files

- `r9_{long2,no1,short1}_s{0..3}.json` with `.log`: the 12 finished training runs.
- `e9_r9_*_{natural,random}.json`: held-out evaluations by `eval_by_query.py`; logs in `eval/`.
- `queue.*` (here and in `eval/`): queue files, git-ignored; `queue.status` records the rc 143 stops.
- `r9_*.pt`: trained side channels, git-ignored, on geof only.
- `architecture/`: the copied-forward W1 page for this round (the last W1 page; rounds 10 and 11 link back to it).
- No standalone summary of this round exists elsewhere in the repo.
