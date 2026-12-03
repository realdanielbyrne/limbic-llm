# Round 15: standard benchmarks on the round 12–14 models

## Task

Evaluate each modified model, and the unmodified model it was built on, on standard public benchmarks, exactly as you would evaluate any model published on Hugging Face. Use each benchmark's standard harness, prompts, few-shot setting, decoding and metric. Report the scores side by side.

This round runs no experiment of our own design. Specifically, it includes no:
- retrieval of inserted facts;
- retriever or one-line stand-ins;
- foreign-store or random-direction controls;
- custom metrics or tasks.

## Models

| Entry | Base model | Modification |
|---|---|---|
| `q35` | `Qwen/Qwen3.5-2B` | none |
| `q35_r12` | `Qwen/Qwen3.5-2B` | round-12 CA2 side channel |
| `q3` | `Qwen/Qwen3-1.7B` | none |
| `q3_r12` | `Qwen/Qwen3-1.7B` | round-12 CA2 side channel |
| `rg` | `google/recurrentgemma-2b-it` | none |
| `rg_r13` | `google/recurrentgemma-2b-it` | round-13 gated memory circuit (everything stored) |
| `rg_r14` | `google/recurrentgemma-2b-it` | round-14 circuit (fixed store budget, write gate, supersede, event-gated context tag) |

**Packaging.** Each modified model is packaged so the harness loads it like any Hugging Face model: the subsystem attaches at load time, and the model then behaves as a normal `transformers` model for `forward`, log-likelihood and `generate`. The harnesses are not modified.

**Subsystem state.** It lives only within one forward pass or one `generate` call, and is separate for each row of a batch. Nothing carries over between requests.

**Settings.** These are taken from the records of the round that built each design and are not tuned on the benchmarks.
- **Round 12:** the CA2 controller's stage-1 design: gist direction, dynamic gain law, gain 0–0.2, reinforce polarity, injected at the middle block.
- **Rounds 13 and 14:** the round-13 plan §2 and the round-14 candidates.

## The circuits act at any input length (Daniel, 17 Nov 2026)

As first built, the round 13–14 circuit reached the model only through read-back, which offers recalled positions to attention as extra columns. On RecurrentGemma, whose attention sees the last 2,048 tokens, that made the circuit inert on shorter inputs.

The circuit must not be limited to a token width. Read-back is therefore defined for every recalled position:
- **Beyond the window:** the recalled span is offered as extra key/value columns at ordinal positions, as before.
- **Inside the window:** the recalled span's keys receive an additive attention-logit bias of ln 2. That is exactly the effect of reading the same span back as a duplicate column. Reading back an in-window position therefore has the same meaning everywhere.

The comparator opens or closes the read gate as designed. Recall is refreshed at span (sentence) boundaries, cued by the current state.

## Benchmarks

| Area | Benchmark | Harness | Note |
|---|---|---|---|
| General knowledge | MMLU, 5-shot | `lm-eval` | |
| Reasoning / maths | GSM8K (5-shot), MATH-500 | `lm-eval` | |
| Instruction following | IFEval | `lm-eval` | |
| Coding | HumanEval+, MBPP+ | `lm-eval` (or `evalplus`) | Substitute for LiveCodeBench: about 2B models are near its floor and its harness needs vLLM, which cannot host the subsystem |
| Agentic tool use | BFCL | `bfcl-eval` | Substitute for τ²-bench, which needs a second model as the user and multi-turn tool use beyond this size. The model is served behind an OpenAI-compatible endpoint, as any local model is for BFCL |

Generative tasks use the model's chat template. Qwen thinking is switched off: Qwen3.5-2B rarely closes its thinking (register P97). The setting is the same for base and modified entries.

Generated code runs only in a sandbox with no network.

The harnesses live in their own virtual environments. Installing them into the shared `.venv` would downgrade `python-dateutil`, `numpy`, `pandas` and `networkx`.

## Order

1. Package the modified models.
2. Tests: with the subsystem detached the output is identical to the base model; batched and unbatched runs agree; no state leaks between requests; the circuit is strictly causal.
3. Smoke-test every benchmark at `--limit 20` to measure throughput.
4. Full runs.

## Output

- **Scores:** `results/evolve/round15/<entry>/` holds the harness's results JSON and the `.log` for each benchmark. Generated samples stay outside the repo, in `/mnt/data/limbic-llm/round15_bench/`.
- **One table:** rows are benchmarks, columns are the seven entries. Each modified model's difference from its base is given with the harness's standard error.
- The run commands.
- **Architecture pages:**
  - draw the round-12 CA2 side channel in its round folder;
  - copy the round-12 and round-14 pages forward to `results/evolve/round15/architecture/`, with this round's change (the any-length read-back) and its scores.
- A short plain-language report.

Follow the repository's guidelines for everything else.
