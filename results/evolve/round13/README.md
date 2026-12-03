# Round 13: the gated memory circuit, step 0b (ranking only)

12 Nov 2026, GPU session on geof. Register P102, DEC17–DEC19, RV5, RV6, W20; NOTEBOOK "Round 13 step 0b". Plan: `research/plans/round13_gated_memory_plan.md` (draft 2, after the adversarial review RV5; approved by Daniel on 12 Nov).

**Question.** Round 12 showed that attention read-back on RecurrentGemma restores facts beyond its window when an oracle picks the entries (P100). Can a hippocampus-shaped circuit (a dentate sparse key, fixed tap-filter banks for context, an episodic store and a CA1 comparator) do the selecting, and does it beat the model's own query-key scores and an off-the-shelf retriever? Step 0 measured this by ranking alone: one forward pass per item, no read-back and no generation.

## Architecture

- Page: `architecture/gated-memory-circuit.html` and `.svg`. This round is the origin of the architecture (DEC17). The page was moved here from `docs/design/` on 15 Nov 2026 and is not modified by this README.
- Copied forward to round 14: `../round14/architecture/gated-memory-circuit.html`.
- Taken over from round 12: the read path of `../round12/architecture/read-back.html` (it was not run in this round).
- Code: `experiments/ca2/circuit.py` (circuit parts), `items13.py` (items), `selectors13.py` (scorers), `rank13.py` (runner).

## Setup (from the JSONs' `args`)

| Setting | Value |
|---|---|
| Models | `google/recurrentgemma-2b` (`chat` off), `google/recurrentgemma-2b-it` (`chat` on); bf16 |
| Input | 8,192 tokens, WikiText-103 test filler, 24 same-form statements per item (passages 120–480 tokens), one queried, question at the end |
| Item types | plain, decoy, jitter, paraphrase, update; 400 per type (half dev, half held out) |
| Cells | `beyond` (statements beyond the 2,048 window), both models; `near` (100 per type), base model only |
| Circuit | early tap 5, deep tap 20; ring buffer 4,096; dentate expansion 4×, top 5%; store entries capped at 48 tokens; comparator λ ∈ {0, 0.03, 0.1, 0.25, 0.5, 1}; gate threshold and signal chosen on 16 dev items |
| Budget | sink 4, 512 read-back columns (recall at 512 and at 32/64/128 columns reported beside top-1) |
| References | `bge-small` retriever; Qwen3-Embedding-4B as an upper reference; the model's own query-key scores per layer and per head; a repaired InfLLM-style arm; a position-only scorer |
| Primary measure | top-1 and MRR of the queried span, held out, pooled decoy + paraphrase (400 items) (DEC18) |
| Seeds | one run per model (`seed` 0) |

## Runs

| File | Cell | Key result (base / -it) | Register |
|---|---|---|---|
| `step0b/rank_rg2b.json`, `rank_rg2b_it.json` | beyond the window, 2,000 items per model | top-1: `bge-small` 0.89 [0.86, 0.92]; Qwen3-Embedding-4B 0.97; best single attention head (layer 5, head 8) 0.52 / 0.43; best layer 0.40 / 0.36; all-layer query-key 0.27 / 0.27; the circuit's dev-chosen scorer (early-tap cosine) 0.32 / 0.47, i.e. −0.57 [−0.62, −0.52] / −0.42 [−0.47, −0.37] against the retriever; dentate key + context tag 0.07 / 0.09; repaired InfLLM-style 0.01 / 0.03 | P102 |
| same | parts, AUC | comparator 0.84 [0.82, 0.86] / 0.74 [0.72, 0.76]; context tag (distance-matched) 0.77 / 0.75; novelty salience (τ = 16) 0.95 / 0.93, confounded by insertion; dentate strength 0.48 / 0.43 | P102 |
| same | wording | model-internal keys 0.70–0.97 top-1 when the question repeats the statement's wording, 0.05–0.20 on paraphrase (retriever 0.78, 4B 0.94) | P102 |
| same | update items | the new statement ranks above the superseded one in 0.25 (`bge`) and 0.13 (4B) of items; best head 0.56 / 0.60. **Not a finding** (RV6.3) | P102 |
| `step0b/rank_rg2b_near.json` | near cell, base model, 50 held out per type | agrees: retriever 0.86, circuit 0.25 | P102 |

## Results and conclusions

- **P102, Supported (ranking only; one run per model).** The circuit's selectors lose to an off-the-shelf retriever at ranking the queried fact beyond the window. The dentate sparse key is not an address: with an exact store, a random sparse code can only add noise to the similarity it is derived from. The comparator and the context tag carry signal. The DEC18 stop rule (a plain selector at ≥ 0.9 held-out top-1) was not formally met (0.89).
- Matching "what" from a verbal cue is the home ground of a trained text encoder, so losing it says little about the rest of the circuit. Time is open: content matching cannot tell the current value from the superseded one.
- **Nothing in round 13 went through generation.** Steps 1–3 of the plan were not run as planned (DEC20); W20 is on hold.
- Process: a 40-item smoke (90 seconds) already showed the ordering that 2,000 items per model confirmed, at about five GPU-hours. From here: cache activations, screen each part on about 50 items with a kill rule written first.
- A literature review (`research/reviews/2026-11-12_hippocampus_models/`) placed the circuit's expected wins in time and order, updating, near-duplicate events, novelty-gated storage and rejecting wrong recalls. That led to round 14 (DEC20).

## Decisions and reviews

- **DEC17:** round 13 is the gated memory circuit on RecurrentGemma; round 12 closes with P90–P101.
- **DEC18:** the change of measure before the real runs. 512 columns hold all 24 statements, so recall at 512 measures form detection; top-1 and MRR became primary.
- **DEC19:** step 0 was superseded by step 0b after the code review RV6.
- **RV5** (review of plan draft 1): narrowed P100 and shaped draft 2.
- **RV6** (code review):
  - RV6.1: the comparator received an unnormalised state.
  - RV6.2: the dentate salience is constant by construction.
  - RV6.3: update items are confounded with recency and the word "now".
  - RV6.4: the near cell ignored `band_others`.
  - RV6.5: query-key queries were not taken at the answer position.
  - RV6.6: minor issues.

## Corrections

- The first step-0 runs, stopped unread at 656 and 456 of 2,000 items because of RV6.1, are not results. They are kept in the archive on geof (`step0/`) and are not in the repo (DEC19).
- Update items show nothing about superseded facts. The updating statement alone contains "now" and is one token longer (RV6.3, literature review). Round 14 rebuilt the items.
- **DEC21 (15 Nov 2026):** retrieving a statement inserted into unrelated text is no longer a test of the architecture.

## Files

- `step0b/`: the three ranking JSONs and their logs. Each JSON is a slimmed copy: per-item rows are dropped, and the salience-product scorers keep only held-out primary-pool top-1 and MRR. The `_archive` key gives the full file's path and SHA-256 on geof (`/mnt/data/limbic-llm/results_archive/evolve/round13/step0b/`). Per-span traces are in `/mnt/data/limbic-llm/round13_traces/`.
- `architecture/`: the origin page of the gated memory circuit.
- The near-cell run on the -it model was cancelled. No `.pt` files.

No standalone summary of this round exists elsewhere in `research/`. The plan (`research/plans/round13_gated_memory_plan.md`) is a design document, not a summary.
