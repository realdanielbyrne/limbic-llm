# Round 15: standard benchmarks on the round 12–14 models

17–18 Nov 2026, GPU session on geof. Register P104, DEC21, DEC22, W22; NOTEBOOK "Round 15". Plan: `research/plans/round15_benchmark_prompt.md`.

**Question.** Evaluated exactly as any model published on Hugging Face, with the standard harnesses and their default settings, does attaching the round-12 side channel or the round 13–14 gated memory circuit change a model's scores on standard public benchmarks? No experiment of our own design was run (DEC21, Daniel: "I do not want bespoke experimental results like the retriever tests to be run in round 15").

## Architecture

- `architecture/ca2-side-channel.html`, `.svg`: copied forward from round 12. The mechanism is unchanged; the page adds the round-15 scores.
- `architecture/gated-memory-circuit.html`, `.svg`: copied forward from round 14. The loop is closed for the first time, and read-back acts at any input length (DEC22); the page adds the round-15 change and scores.
- Code: `experiments/bench/` (`attach.py` protocol, `ca2_attach.py`, `circuit_lm.py`, `models.py`, `run_lmeval.py`, `run_bfcl.py`, `serve.py`, `summarise.py`, `launch_full.sh`); tests `tests/test_bench_*.py`.

## Setup

| Setting | Value |
|---|---|
| Entries | `q3` Qwen3-1.7B; `q3_r12` + round-12 CA2 side channel; `q35` Qwen3.5-2B; `q35_r12` + CA2; `rg` RecurrentGemma-2b-it; `rg_r13` + round-13 circuit (every span stored); `rg_r14` + round-14 circuit (running 25% budget, supersede, write gate, event-gated context tag) |
| Round-12 settings | `law:agree:reinforce`: gist direction, gain 0–0.2 smoothed (leak 0.9); Qwen3 read 14 / inject 15, Qwen3.5 read 12 / inject 13 (`<entry>/r12_settings.json`). This arm had not been run in round 12 |
| Circuit settings | from the round 13–14 records (`circuit_lm.SETTINGS`, with sources); nine design choices the records did not fix are listed in `circuit_lm.DESIGN` |
| Harnesses | lm-eval 0.4.13 (in process, `HFLM` on the attached model); bfcl-eval 2026.3.23 against an OpenAI-compatible local server (`serve.py`). Each in its own venv under `~/limbic-data/venvs/` |
| Benchmarks | MMLU 5-shot (acc); GSM8K 5-shot (exact match, flexible extract); MATH-500 `minerva_math500` 4-shot (math_verify); IFEval (prompt-level strict); HumanEval+ (pass@1, instruct format derived from lm-eval's `humaneval_instruct`); MBPP+ 3-shot (pass_at_1, completion format); BFCL single turn, 3,641 items (accuracy) |
| Substitutions | HumanEval+ and MBPP+ for LiveCodeBench (its harness needs vLLM, which cannot host the hooks); BFCL for τ²-bench (needs a second model as the user) |
| Decoding | greedy; lm-eval's default generation limits (256 tokens on GSM8K and MATH-500, which cut many MATH-500 answers); chat template on for generative tasks except MBPP+; Qwen thinking off (also in BFCL, by the server) |
| Batching | Qwen generation at 32; MMLU at 1 for every entry; RecurrentGemma generation at 1 (padded batches are wrong in transformers 5.22.1), eager attention |
| Sandbox | generated code ran under `bwrap --unshare-net`, offline |
| Seeds | one greedy run per entry; no control arm (DEC21) |

## Results

`summary.md` and `summary.json` (built by `experiments/bench/summarise.py` from the harnesses' per-item records). Scores:

| Benchmark | q3 | q3_r12 | q35 | q35_r12 | rg | rg_r13 | rg_r14 |
|---|---:|---:|---:|---:|---:|---:|---:|
| MMLU | 0.603 | 0.602 | 0.572 | 0.573 | 0.428 | 0.424 | 0.425 |
| GSM8K | 0.703 | 0.711 | 0.622 | 0.630 | 0.129 | 0.128 | 0.125 |
| MATH-500 | 0.254 | 0.244 | 0.148 | 0.142 | 0.074 | 0.086 | 0.074 |
| IFEval | 0.677 | 0.667 | 0.660 | 0.664 | 0.226 | 0.248 | 0.240 |
| HumanEval+ | 0.610 | 0.604 | 0.463 | 0.488 | 0.171 | 0.152 | 0.152 |
| MBPP+ | 0.553 | 0.545 | 0.392 | 0.370 | 0.389 | 0.378 | 0.384 |
| BFCL | 0.666 | 0.661 | 0.610 | 0.620 | 0.319 | 0.332 | 0.316 |

Modified minus base on the same items, 95% paired bootstrap; intervals that exclude zero: `q35_r12` BFCL +0.010 [+0.004, +0.018]; `rg_r13` BFCL +0.013 [+0.004, +0.023]; `rg_r13` IFEval +0.022 [+0.000, +0.044] (at the edge). All other 25 intervals include zero; the largest point losses are `q35_r12` MBPP+ −0.021 and the circuits' HumanEval+ −0.018.

## Conclusions

1. **None of the three architectures changes standard benchmark performance by a measurable amount.** Every modified entry is within 2.5 points of its base on every benchmark; three of 28 comparisons are marginally positive, about what chance gives.
2. **They do change answers.** Tens to hundreds of answers flip in each direction on every benchmark, in about equal numbers.
3. **RecurrentGemma-2b-it is a weak base for this test** (GSM8K 0.13; BFCL non-live 4.6%, live 8.1% on BFCL's own summaries).

## Files

- `<entry>/<bench>.json`, `.meta.json`, `.log`: lm-eval results, run metadata (versions, git, command, timing, peak memory, attachment) and console log.
- `<entry>/bfcl.json`, `bfcl_data_*.csv`, `bfcl.log`: BFCL per-category scores and tables.
- `smoke/<entry>/`: the 20-item smoke runs used to size the full runs (not results).
- `summary.md`, `summary.json`: the scorecard.
- Generated text (lm-eval samples, BFCL outputs, server logs) is outside the repo, in `/mnt/data/limbic-llm/round15_bench/` on geof.

Run time: q3 0.7 h, q3_r12 0.8 h, q35 0.9 h, q35_r12 1.0 h, rg 4.6 h, rg_r13 8.7 h, rg_r14 9.0 h (both GPUs).
