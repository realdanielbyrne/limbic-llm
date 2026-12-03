# Round 8: the last attempt under DEC2, and the track closes

3 Nov 2026. Source: `research/NOTEBOOK.md`, "Round 8: the last attempt under DEC2, and the track closes", "Why W1j failed: a diagnosis" and "Is W1j fixable? Novelty is the wrong trigger; the declarative statement is the right one" (all 3 Nov); register rows P39–P45, DEC2, B17.

**Question.** Round 7 left W1i's best recipe at 1 of 5 seeds, with the failing seeds stuck on a plateau where the event detector, the context key and the goal read weight must co-adapt. Round 8, the last allowed under DEC2's stop rule, attacked that barrier directly with three arms (Daniel: "build W1j and run round 8 with all three arms"), 5 seeds each:
- **W1j:** a built-in CA1 comparator, so the event gate starts with structure;
- **curriculum:** train on 1 code, then 2, then 3 (backlog W10);
- **both.**

The diagnostics that followed asked why W1j failed, whether any novelty signal marks the facts, and whether the frozen LLM's own representation of a declarative statement does.

## Architecture

[`architecture/w1-side-memory.html`](architecture/w1-side-memory.html) ([`.svg`](architecture/w1-side-memory.svg)), copied forward from [round 7](../round7/architecture/w1-side-memory.html). Outlined as changed:
- **CA1 comparator (new; W1j, `experiments/evolve/w1j_ca1.py`, `W1jSide`, 3,373,154 parameters = W1i + κ, one per head).** The chain store S's own delta-rule prediction error, err_t = ‖v_t − α_t S_{t−1} a_{t−1}‖², made scale-free (rel_t = err_t / ‖v_t‖²), taken against its recent running mean (λ 0.9) and detached, is the novelty n_t. It is added to the event logit: e_t = σ(w_e·x_t + b_e + κ_h n_t), κ_h learned, starting at 4 (`--w1j-kappa 4`, `--w1j-baseline 0.9`).
- **Event detector:** its logit carries κn in the W1j arms.
- **Training input:** `run.py --needle-curriculum 1:1500,2:1500`: 1 code for 1,500 steps, 2 for 1,500, then 3; evaluation always uses 3.

Everything else is round 7's recipe: W1i's chain store and event-gated goal field, refractory 0.95, event bias −2, natural filler, clock, CA1 injection control.

## Setup (from the JSONs' `args` and `candidate`)

Qwen3-1.7B-Base, bf16 base with float32 side channels; block window 64 on all 28 layers; scattered layout (8); seq 512, batch 8, lr 1e-3, 6,000 steps, tap 21, 3 pairs at evaluation; natural training filler (WikiText-103 train, 5M characters); seeds 0–4 per arm. Evaluations: 3 codes, seq 512, 384 sequences per filler (held-out WikiText-103 test, and random); windowed exact 0.000 and full attention 1.000 in all 30. A seed "learned selection" at digit 1 ≥ 0.95 at every queried rank on both fillers.

## Runs

From `r8_*.json` (final logged training loss, one batch of 8) and `e8_r8_*_{natural,random}.json`. The ε columns of the `w1j` and `w1jcur` rows are W1i's detector without κn (B17, below).

| Run | Seed | Train loss (final) | Natural: digit 1 / exact | Natural digit 1 by rank | Random: digit 1 / exact | Random digit 1 by rank | ε overall / first digits (natural) |
|---|---|---|---|---|---|---|---|
| `r8_w1j_s0` | 0 | 0.273 | 0.419 / 0.352 | 0.466 / 0.397 / 0.394 | 0.427 / 0.333 | 0.374 / 0.431 / 0.468 | 0.075 / 0.144 |
| `r8_w1j_s1` | 1 | 0.239 | 0.424 / 0.310 | 0.450 / 0.357 / 0.465 | 0.435 / 0.333 | 0.296 / 0.454 / 0.532 | 0.122 / 0.129 |
| `r8_w1j_s2` | 2 | 0.674 | 0.432 / 0.339 | 0.489 / 0.421 / 0.386 | 0.458 / 0.323 | 0.330 / 0.454 / 0.568 | 0.171 / 0.200 |
| `r8_w1j_s3` | 3 | 0.225 | 0.438 / 0.333 | 0.496 / 0.405 / 0.409 | 0.458 / 0.357 | 0.357 / 0.438 / 0.561 | 0.191 / 0.283 |
| `r8_w1j_s4` | 4 | 0.265 | 0.411 / 0.302 | 0.427 / 0.437 / 0.370 | 0.448 / 0.344 | 0.304 / 0.392 / 0.619 | 0.138 / 0.168 |
| `r8_cur_s0` | 0 | 0.123 | 0.992 / 0.839 | 0.985 / 1.000 / 0.992 | 0.977 / 0.852 | 0.983 / 0.962 / 0.986 | 0.095 / 0.316 |
| `r8_cur_s1` | 1 | 0.234 | 0.435 / 0.326 | 0.443 / 0.437 / 0.425 | 0.453 / 0.349 | 0.365 / 0.446 / 0.532 | 0.147 / 0.101 |
| `r8_cur_s2` | 2 | 0.407 | 0.401 / 0.307 | 0.405 / 0.405 / 0.394 | 0.435 / 0.320 | 0.252 / 0.423 / 0.597 | 0.184 / 0.114 |
| `r8_cur_s3` | 3 | 0.175 | 0.997 / 0.844 | 1.000 / 1.000 / 0.992 | 0.966 / 0.844 | 0.974 / 0.969 / 0.957 | 0.116 / 0.209 |
| `r8_cur_s4` | 4 | 0.012 | 0.997 / 0.826 | 0.992 / 1.000 / 1.000 | 0.987 / 0.833 | 0.974 / 0.992 / 0.993 | 0.111 / 0.236 |
| `r8_w1jcur_s0` | 0 | 0.309 | 0.424 / 0.331 | 0.458 / 0.405 / 0.409 | 0.398 / 0.312 | 0.243 / 0.438 / 0.489 | 0.106 / 0.175 |
| `r8_w1jcur_s1` | 1 | 0.306 | 0.453 / 0.320 | 0.412 / 0.437 / 0.512 | 0.453 / 0.339 | 0.374 / 0.415 / 0.554 | 0.090 / 0.092 |
| `r8_w1jcur_s2` | 2 | 0.341 | 0.398 / 0.305 | 0.382 / 0.349 / 0.465 | 0.448 / 0.339 | 0.296 / 0.423 / 0.597 | 0.164 / 0.259 |
| `r8_w1jcur_s3` | 3 | 0.334 | 0.411 / 0.318 | 0.473 / 0.310 / 0.449 | 0.443 / 0.352 | 0.391 / 0.408 / 0.518 | 0.139 / 0.160 |
| `r8_w1jcur_s4` | 4 | 0.004 | 1.000 / 0.826 | 1.000 / 1.000 / 1.000 | 0.995 / 0.833 | 0.983 / 1.000 / 1.000 | 0.147 / 0.313 |

Diagnostics (no training; each with a `.log`):

| File | Script | What it measures | Register |
|---|---|---|---|
| `diag_novelty.json` | `diag_novelty.py` | W1j's comparator signals by token class (first digits, other digits, fact head, filler, query) for the 10 W1j runs, 5 W1i curriculum runs and 2 fresh initialisations | P42 |
| `diag_surprise.json` | `diag_surprise.py` | Novelty measures at initialisation, first digit against filler: the LM's surprisal, change in h, an untrained delta store | P43 |
| `diag_declarative.json` | `diag_declarative.py` | One fixed direction at block 21 fit on generic declarative bindings (12 templates, none with "code for"), tested on held-out templates and on the task | P44 |
| `diag_varlen.json` | `diag_varlen.py` | P44's direction on statements padded to 5–38 tokens | P45 |

## Results and conclusions

- **P39, Refuted.** W1j learned selection on 0 of 5 seeds (digit 1 0.41–0.46, exact 0.30–0.36), including seed 0, which learns without it.
- **P40, Partly.** The curriculum learned on 3 of 5 seeds (0, 3, 4), exact 0.83–0.84 natural and 0.83–0.85 random, digit 1 ≥ 0.96 at every rank: the best reliability so far, but below DEC2's 4 of 5, with exact just under 0.85. Learning the event and goal parts on a 1-code version first helps them co-adapt.
- **P41, Refuted.** W1j plus the curriculum: 1 of 5 (seed 4; exact 0.83 / 0.83), worse than the curriculum alone.
- **P42 (diagnosis).** At initialisation the novelty points the wrong way: relative error 0.37–0.39 at the facts' first digits and 0.27–0.32 at the other digits, against 0.51–0.53 in filler (AUC 0.24 natural, 0.34–0.40 random). At κ = 4 it lowers ε at first digits (0.14 → 0.09, seed 0) and raises it on filler. κ is inert (3.72–3.99 after training in all 10 W1j runs). After training the term is unbounded and head-specific. Novelty becomes selective only once selection is learned (one passing W1i head, AUC 0.995): a consequence of a trained CA3, not a trigger for one. Passing runs share one head with ε ≥ 0.78 at first digits and ≤ 0.06 on filler; necessary, not sufficient.
- **P43, Refuted.** No novelty measure marks the facts at initialisation: LM surprisal AUC 0.48 natural and 0.00 random (the codes are *less* surprising than filler; the frame " The code for NAME is" is the surprising part, 6.5 nats); change in h 0.25; untrained delta store 0.29 / 0.39.
- **P44, Supported (no training).** The frozen LLM's representation of "a value is being asserted for a key" marks first digits at AUC 1.00 against filler on both fillers (0.989 on the fitting templates and 0.985 on 4 held-out ones; 0.999 against digits in natural filler; 1.00 against tokens after is/was/are/were). The event detector's target is linearly present in h, so the seed barrier is an optimisation problem, not a representational one. Not to be used as a component (DEC5 rejected).
- **P45, Supported (no training).** The trigger holds for statements of 5–17 tokens (stronger with modifiers) and weakens, but stays at AUC ≥ 0.98, with an interrupting clause (24–38 tokens).
- **DEC2 outcome.** Rounds 7 (1 of 5) and 8 (best 3 of 5) both missed criterion 1, so by the stop rule the side-memory track was **closed as "capable but not reliably learnable"** (RESULTS.md §4.9). DEC3 reopened it the same day for rounds 9–10 (see [`../round9/`](../round9/README.md)).

## Corrections and later context

- **Notebook correction (3 Nov) to round 8's first reading.** The round-8 entry first called the CA1 novelty "unselective" and suggested a gain starting near 0 as the next variant. The bracketed correction, from P42: at initialisation the novelty is *lower* at first digits than in filler, so κ = 4 suppresses the start writes; κ never moved, so a gain starting near 0 would stay near 0.
- **B17 (open in the register).** `eval_by_query.py` calls `side.loop.event_strength(x)` without W1j's κn, so the ε fields (`eps_mean_all_tokens`, `eps_mean_at_fact_digit1`) of `e8_r8_w1j*` are W1i's detector alone, not the gate W1j ran. Accuracies are unaffected. The ε of the gate as run is in `diag_novelty.json`.
- **Process note** (`evolution_protocol.md`): one extra queue worker on a GPU already 95–97% busy gave no speed-up (7.1 against 7.5 steps/s), and made the evaluation queue start before the extra worker's last run finished, so two evaluations were rerun.
- RV4.E8 (open): P42–P43's novelty result must keep its scope (templated declarative facts) and be set against HOLA and EM-LLM, which write by surprise. RV4.E4 (open): the 4-of-5 bar cannot separate recipes statistically.
- `results/README.md` has no round-8 entries (no file superseded or pre-bf16-fix).

## Files

- `r8_{w1j,cur,w1jcur}_s{0..4}.json` with `.log`: the 15 training runs (`needle_curriculum` recorded for the curriculum arms).
- `e8_r8_*_{natural,random}.json`: held-out evaluations by `eval_by_query.py`; logs in `eval/`.
- `diag_{novelty,surprise,declarative,varlen}.json` with `.log`: the diagnostics above.
- `diag_declarative.direction.pt` and `r8_*.pt`: the fitted direction and the trained side channels, git-ignored, on geof only.
- `queue.*` (here and in `eval/`): queue files, git-ignored.
- `architecture/`: the copied-forward W1 page for this round.
- No standalone summary of this round exists elsewhere in the repo.
