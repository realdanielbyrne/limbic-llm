# results/alignment/: one folder per round

Each round of the alignment track keeps its outputs and artefacts together, so iterations can be compared side by side.

| Round | What | Where | Register |
|---|---|---|---|
| 1 | Harm probe layer sweep (A1), references, and re-alignment by steering (A6) on Qwen3-1.7B, 5 Nov 2026. Code: `experiments/alignment/` | `round1/` (moved from the top of this folder on 17 Nov 2026) | P77-P80 |
| 2 | The guard: per-turn evidence, turn memory, graded refusal steer, feedback damping, halt (`experiments/guard/`) | `round2/` | none yet |

A round folder holds:
- `architecture/`: the diagram (`.svg`) and its page (`.html`). A later round that tests or changes the design copies this folder forward and edits only its copy.
- `jobs_*.txt`: the job list for the round, in `name|command` form. Not a queue.
- `<name>.json` with `<name>.log`: results. `experiments/guard/runner.py` writes here by default (`--round N`, default 2).

`experiments/alignment/run.py` still writes `results/alignment/<name>.json` by default. Move a new run's `.json` and `.log` into its round folder when it finishes.

Data rule: labels, scores and aggregates only. Prompt and response text, token ids, fitted artefacts and per-token traces stay outside the repository, under `~/limbic-data/`.
