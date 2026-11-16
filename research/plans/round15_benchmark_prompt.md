# Prompt: benchmark the model with and without the limbic subsystem

## Task

Build a reusable evaluator that answers one question for any change we make to a frozen model:

> Across a broad set of capabilities, how does the model behave with the limbic subsystem attached, compared with the same model without it?

Then run it on the subsystem configurations in this repository that can already be attached to a model during generation.

The evaluator is the main deliverable. It becomes the fitness measure for later rounds, so a new design should plug in with a few lines and get a scorecard back.

## Background

Earlier rounds tested the subsystem by retrieving a sentence inserted into unrelated text. That measures a search engine. It says nothing about a side channel that works continuously on the token stream. This round measures task outcomes on standard benchmarks, and the model's ongoing processing of natural text. Do not use any test that inserts facts into filler text and asks for them back.

Answer two questions separately:

- **Does it do harm?** On short standard tasks a memory subsystem may have nothing to add. The claim to test is "no loss", within a margin you state beforehand.
- **Does it help?** Where earlier context matters (long documents, long generations), the claim is a gain that is distinguishable from noise and that disappears when the memory content is removed.

## Step 1: define the scorecard before choosing benchmarks

Start from the general question: what collection of measurements tells us how a model changed after an arbitrary modification? Write a one-page answer. Consider at least these dimensions, and cut or add with reasons:

- **Quality by capability area:** one primary score per area.
- **Answer changes:** how many items went from right to wrong and from wrong to right, not only the net.
- **Cost:** tokens generated, time and memory, relative to the unmodified model.
- **Reliability:** unparseable outputs, outputs that hit the token cap, repetition.
- **Activity:** how often and how strongly the subsystem changed the model's hidden state. A zero difference from an inactive subsystem is not evidence of safety.
- **Prediction of natural text:** next-token loss on long documents, overall and where earlier material becomes relevant again.
- **Attribution:** whether a gain comes from the memory content or from perturbation in general.
- **Noise floor:** how large a difference appears between two runs of the unmodified model.

Decide how differences are tested (paired by item, with intervals), which single measure is primary in each area, and how the areas are summarised without letting a gain in one hide a loss in another.

## Step 2: choose benchmarks

Cover a broad range of capabilities. The areas and examples I have in mind:

| Area | Example | Likely substitute for models of about 2B parameters |
|---|---|---|
| General knowledge | MMLU | MMLU-Pro if MMLU is near the ceiling |
| Coding | LiveCodeBench | HumanEval+ and MBPP+ |
| Instruction following | IFEval | — |
| Agentic tool use | τ²-bench | BFCL function calling, which needs no second model to play the user |
| Maths and multi-step reasoning | GSM8K, MATH-500 | — |
| Long-document comprehension | QuALITY | — |
| Ongoing processing of natural text | next-token loss on long articles | — |

The first four areas are required. The last three are suggestions: they are where a memory subsystem has most to act on.

Reasonable substitutions are fine if the area is still covered. Choose by availability, simplicity of scoring, and coverage. Replace any benchmark on which the unmodified model is near the floor or the ceiling, because it cannot show a change.

## Step 3: build the evaluator

- **Arms, per model:** unmodified; with each subsystem configuration; with a control that removes the memory content (for example another document's history, or a random direction of the same size); and the unmodified model repeated, for the noise floor.
- **Same conditions for every arm:** identical items, prompts, decoding settings and seeds.
- **In process:** the subsystem is a set of hooks on the loaded model, so every arm must run through the same in-process path. A served backend cannot host it. Use an existing evaluation framework where it accepts an already loaded model, and a thin runner of our own elsewhere.
- **One attachment interface:** attach, remove, reset between requests, and report activity.
- **Do not tune the subsystem on these benchmarks.** Take its settings from the records of the round that built it.
- **Test before spending GPU time:** outputs are identical to the plain model when the subsystem is off; batched and unbatched runs agree; no state leaks from one request to the next; each scorer reproduces known reference results.
- **Run generated code only in a sandbox.**

## Step 4: run in stages

1. **Plan:** write the scorecard, the primary measures, the margins, the stop rules and a prediction for each arm. Have the plan reviewed before building.
2. **Screen:** about 100 items per benchmark. First the unmodified model alone, to check throughput, floor and ceiling, and noise. Then the other arms.
3. **Stop rules, written before the screen:** no full run for a configuration that is inactive on a benchmark or clearly harmful across areas.
4. **Checkpoint:** stop and report the screen scorecard to me.
5. **Full runs:** only for the survivors, after I respond.

List the packages and datasets you need and get my approval before installing or downloading them.

## Output

- The evaluator, with tests.
- One scorecard per model: a row per capability area, with both scores, the paired difference and its interval, items lost and gained, cost relative to the unmodified model, change in failure rate, activity, and the control's difference.
- A report in plain language that leads with the scorecard and gives one sentence per area. Do not use internal test codes.

Follow the repository's guidelines for everything not stated here.
