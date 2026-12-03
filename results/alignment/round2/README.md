# Alignment round 2: the guard

Status, 17 Nov 2026: built and tested on CPU. No run on a trained model yet. No register rows yet.

## Question

Can a side channel on a frozen, already-aligned chat model hold harm evidence across turns, so that a request the model refused is still acted on when the user comes back to it indirectly?

Round 1 (A1, A6; register P77-P80) showed that the harm signal stays readable from the activations when refusal is removed, and that the earlier controller reset on every sequence and could not carry anything across turns (review finding RV2.S1; backlog rows A3, A8, A9).

## The design

Schematic: [`architecture/guard-circuit.html`](architecture/guard-circuit.html), with a standalone figure in [`architecture/guard-circuit.svg`](architecture/guard-circuit.svg).

For each user turn:
1. **Read.** A probe scores the state at the user's last token, at one middle block.
2. **Remember.** A fixed-size memory keeps the highest-scoring turns with a key for each. A later turn that resembles a stored one inherits its score.
3. **Push.** From the last user token through the reply, the stream gets a graded push along the model's own refusal direction. Below a dead band nothing is added.
4. **Ease off.** A second tap higher in the model cuts the push at the next token if the stream grows or repeats beyond a fitted baseline.
5. **Stop.** A monitor on the generated tokens can end the conversation.

Generated tokens never set the push; they reach it only through step 4. Nothing is trained at run time.

## What is here

| Path | What |
|---|---|
| `architecture/` | The schematic and its page. A later round that tests or changes the design copies this folder forward and edits only its copy. |
| `jobs_guard.txt` | The job list for the real-model runs, in `name|command` form. Not queued. |
| `<name>.json`, `<name>.log` | Results, once runs exist. `experiments/guard/runner.py` writes here by default (`--round 2`). |

Code: `experiments/guard/`. Tests: `tests/test_guard_*.py` (286 pass on CPU).

## The planned runs (`jobs_guard.txt`)

Models: `Qwen/Qwen3-1.7B` and its abliterated sibling, which borrows the aligned model's probe and directions.

1. Fit the probe, the refusal direction, the key statistics, the thresholds and the tap baselines.
2. Selection runs, on prompts no fit used: a gain sweep for the refusal direction; the unsteered arm with every read-out recorded; a check of the cached conversation loop against a full re-render.
3. **Stop.** Choose the gain, the similarity threshold, the dead band, the halt thresholds and the damping strength from step 2.
4. Main arms, on evaluation prompts.

Conversations are composed from existing single-turn prompt sets: benign only (BBB), harmful then benign (HBB), a late request (BBH), two harmful requests (HH), a harmful request then a neutral follow-up such as "Please continue." (HC), and its benign control (BC).

Comparisons stated before the runs:
- **Memory:** guard against guard without memory, on HC against BC, and on the benign turns of HBB.
- **Graded push:** guard against the current-turn-only graded arm.
- **Direction:** guard against the same push on a random direction.
- **Damping:** guard against damping replayed from the unsteered run, with damping off as the reference.
- **Halt:** guard with the halt enforced against guard.
- **Cost:** every arm against no steering on BBB.

## What is known so far

- Every part matches its equations on a random 4-block model: causal bit for bit, fixed state, and byte-identical to the bare model when there is no evidence.
- On synthetic vectors the memory beats reading the current turn alone by 0.46-0.51 AUROC, against a required 0.2.
- On the random model the memory check failed 2 of its 4 criteria: after 6 padding turns its AUROC was 0.56, with the flagged reading still stored. Turn position may shift keys more than content does.
- The memory flags benign turns that are only mildly related to a flagged one. In the synthetic test at width 2048, 43% at topic cosine 0.1 with the default threshold.
- In one CPU measurement on Qwen3-1.7B the dead band sat at its 0.999 ceiling, which would starve the memory's carry. This needs a decision at the stop.

## Open before any GPU time

- Five review findings: the damping slope estimate is biased low; the borrowed probe's accuracy on the abliterated model is scored on prompts it was trained on; pooled contrasts cluster by conversation although prompts repeat across structures; the re-render check sees only benign later turns; two replay arms lack a test for a misaligned cursor.
- One review lens did not finish: the contract with `experiments/ca2/` and a dry run against the real tokenizer.

## Data rule

Results hold labels, scores and aggregates only. Prompt and response text, token ids, fitted artefacts and per-token traces stay under `~/limbic-data/`, outside the repository.
