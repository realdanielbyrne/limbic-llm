# Round 14: the circuit under a bounded store, stage A (screen)

12–13 Nov 2026, GPU session on geof. Register P103, DEC20, RV7, W21, and DEC21, which closed this line of tests; NOTEBOOK "Round 14 stage A". Plan: `research/plans/round14_plan.md` (draft 2, after the adversarial review RV7; approved by Daniel on 12 Nov).

**Question.** Round 13 showed that on an exact store a retriever beats the circuit at "what" matching (P102). RV7 then showed that on an exact store with positions, one-line rules solve updating and context binding by construction. So round 14 asked: **under a fixed store budget**, does the circuit's write policy keep and return the right things better than one-line policies at equal budget? The parts tested were supersede-at-write, the novelty write gate, the context tag and the comparator. Each part is credited only if it beats its one-line stand-in with everything else fixed. The round ran as a screen-first loop on cached activations, with an archive of candidates (DEC20).

## Architecture

- Page: `architecture/gated-memory-circuit.html` and `.svg`, copied forward from round 13 (`../round13/architecture/gated-memory-circuit.html`). The boxes this round changed are outlined, and the table gives each stage's change, test, result and one-line stand-in. This README does not modify it.
- Code: `experiments/ca2/items14.py` (items), `bench14.py` (cache, scoring API, leak checks), `baselines14.py` (one-line stand-ins), `candidates14.py` (circuit parts).

## Setup (from the JSONs' `args` and the register)

| Setting | Value |
|---|---|
| Model | `google/recurrentgemma-2b` only, bf16; activations cached once (`/mnt/data/limbic-llm/round14_cache/rg2b/`, about 50 GB) |
| Input | 8,192-token items |
| Split | `dev`, 50 items per test; thresholds fitted on the same items (dev-fit); no held-out run |
| Tests | T1 update (store budget 25% / 50% of statements); T3 context binding; T4 rejecting recalls (AUC); T5 write gate on natural text (needed spans kept at 5% / 10%); T6 read-path regression; FactConsolidation 6K single-hop (retrieval-only proxy) |
| Promote / kill | plan §3.5 (bars sized for n = 200): promote at a gain ≥ 0.20 top-1 (≥ 0.10 AUC on T4) over the best baseline with a paired lower bound above 0; kill after two successive mutations with gain below 0.05 |
| Seeds | one run (`seed` 0, 2,000 bootstrap draws) |

## Runs (generation 0 and generation 1)

Each candidate's primary metric is against the best baseline of its test, as recorded in `archive.jsonl` (verdict `below` for all 12 candidates).

| Candidate (`screen50/<name>.json`) | Parent | Test | Candidate | Best baseline | Gain |
|---|---|---|---|---|---|
| Supersede | gen0 | T1 top-1, 25% / 50% | 0.58 / 0.56 | wording dedup 0.90 / 1.00 | −0.32 / −0.44 |
| SupersedeGate | gen0 | T1 | 0.52 / 0.62 | wording dedup 0.90 / 1.00 | −0.38 / −0.38 |
| Separation (sparse code) | gen0 | T1 | 0.20 / 0.40 | wording dedup 0.90 / 1.00 | −0.70 / −0.60 |
| SeparationDense | gen0 | T1 | 0.24 / 0.46 | wording dedup 0.90 / 1.00 | −0.66 / −0.54 |
| ContextTag (ungated) | gen0 | T3 top-1 | 0.34 | scene tag from preceding text 0.58 | −0.24 |
| WriteGate (novelty) | gen0 | T5 kept, 5% / 10% | 0.16 / 0.24 | new capitalised name first 0.42 / 0.62 | −0.26 / −0.38 |
| Comparator | gen0 | T4 AUC | 0.60 | retriever margin 0.84 | −0.24 |
| WhatHeads (head re-rank) | gen0 | T6 top-1; FactConsolidation proxy | 0.82; 0.46 | `bge-small` 0.86; BM25 0.64 | −0.04; −0.18 |
| EventTag (hard novelty event) | ContextTag | T3 | 0.48 | RG-LRU scene tag 0.62 | −0.14 |
| GatedSlowTag (gated slow bank over span embeddings) | ContextTag | T3 | 0.64 [0.50, 0.76] | RG-LRU scene tag 0.62 | +0.02 |
| GatedSlowState (fully internal) | ContextTag | T3 | 0.46 | RG-LRU scene tag 0.62 | −0.16 |
| SceneGate | Comparator | T4 AUC | 0.58 | retriever margin 0.84 | −0.26 |

References from P103:
- T3: the true scene sentence as the tag gives 0.98. The plain retriever gives 0.30.
- T3 event detection (scene sentence against filler), AUC: RG-LRU gate 0.97, novelty 0.86–0.92. The latest detected event is the true scene sentence for 0.47 (RG-LRU) and 0.13–0.21 (novelty) of statements.
- T1: with nothing evicted, the plain retriever picks the current value in 0.30 (chance 0.29), so RV6.3's item flaw is gone.
- T5: the oracle keeps 0.60 / 0.94 of the needed spans.
- FactConsolidation: the latest fact matching the question's words scores 0.98.

The archive's FactConsolidation figure for WhatHeads (BM25 0.64) is a different row (`full/top1_proxy`) from the register's 0.98.

## Results and conclusions

- **P103, Supported as a screen result** (dev-fit, n = 50, one model). Under a fixed store budget, no circuit part beats its one-line stand-in. A wording rule solves updating, and the model's own recurrent gate is the best event detector. No candidate was promoted: every family is below +0.05 in two generations, or faces a baseline at the ceiling (T1).
- On T3 the read side works (0.98 with the true scene sentence). The failure is in finding, at write time, which sentence set the scene. The hard kind of T4 is the same binding problem. T5's label is a string rule, so a string rule is hard to beat by construction.
- Headroom remains on T3 (0.64 against 0.98). The missing piece is precise event detection at a low base rate.
- **Stages B (confirm on held-out items, both models) and C (generation) were not run.** W21 stopped at the stage-A human checkpoint.
- Process: the cache took about 12 GPU-minutes, and each candidate took 3–4 CPU-minutes. The item agent, attacking its own items, supplied three baselines the plan lacked; two became the best baseline of their test.

## Decisions and reviews

- **DEC20:** round 14's design. Beyond-window cued recall is kept only as a read-path regression check. A new protocol rule: no full-size run of a candidate that has not cleared a screen.
- **RV7** (review of plan draft 1), answered in draft 2:
  - RV7.1–RV7.2: updating and context binding were solvable by trivial rules on an exact store.
  - RV7.3: most seeds were baselines, not circuit parts.
  - RV7.4–RV7.5: item flaws in T4 and T5.
  - RV7.6: the screen bars did not fit n = 50.
  - RV7.7: leaks, missing arms and cost.
- **DEC21 (15 and 17 Nov 2026):** round 15 runs standard public benchmarks only. Retrieval of inserted facts is no longer a test of the architecture.

## Corrections

None recorded against this round's files. The screen bars of plan draft 2 called for 200 dev items per test (RV7.6). The runs used 50, and the register reads them as a screen at n = 50.

## Files

- `archive.jsonl`: one line per candidate (12 lines): parameters, code hash, parent, hypothesis, fitted thresholds, leak checks, screen metrics and verdict.
- `screen50/<Candidate>.json`, `.log`: the candidate and every baseline of its tests on 50 dev items.
- `screen50/diag_*.log`: failures by item attribute. `diag_EventTag.log` holds the event-detection analysis for T3.
- `architecture/`: the copied-forward page.
- The activation cache is on geof only. It is rebuilt deterministically by `bench14.py build-cache`, and the 8-item smoke cache is in `round14_cache/smoke/`. Datasets are at `/mnt/data/limbic-llm/datasets/MemoryAgentBench/`; Book-SORT is gated and was not downloaded. No `.pt` files.

No standalone summary of this round exists elsewhere in `research/`. The plan (`research/plans/round14_plan.md`) is a design document, not a summary.

Not determined from the records: which three baselines the item agent supplied. The notebook does not name them.
