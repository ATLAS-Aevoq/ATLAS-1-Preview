# Model card — ATLAS-1-Preview

## What this is

A research preview of a language model whose internal representation is a dynamic particle
field rather than a stack of token-mixing blocks. It is trained from scratch in this
repository. No pretrained weights, no external tokenizer, no distillation from another
model.

## Specification

| Item | Value |
| --- | --- |
| Parameters | 8.9M at 8192-token vocabulary, 7.3M at 2124-token vocabulary |
| Field dimension | 256, with regions of 32, 64, 128 and 256 |
| Shape dimension | 32 |
| Blocks | 4, two relaxation steps each |
| Heads | 4 |
| Interaction window | 16 positions each way |
| Context | 256 tokens |
| Vocabulary | byte-level BPE learned from the training corpus |
| Export | float16, roughly 14 MB, loaded directly by the browser |
| Runtime | pure JavaScript, CPU only, no WebGPU, no WASM |

## Intended use

Demonstrating and studying the particle-field formulation: training it, inspecting the
field, and talking to it in a browser. It is a preview of an architecture, not a product.

## Out of scope

- Factual reliability. The corpus is megabytes, the compute is minutes. The model has not
  seen enough text to be a knowledge base and should not be trusted for factual claims.
- Any safety-critical, medical, legal or financial use.
- Long-form coherence beyond a few sentences.

## Training data

Two sources, both assembled by `atlas/corpus.py`:

1. Public domain prose from Project Gutenberg, for orthography, punctuation and the rhythms
   of English.
2. Generated structured material covering logic (syllogisms, truth tables, arithmetic and
   sequence completion), factual question/answer pairs, definitions, explanations, and
   creative writing prompts with sample responses.

The generated portion exists because a preview at this compute scale needs dense, clean
signal more than it needs volume. It is templated, which limits diversity, and that
limitation shows up as repetition in generation.

## Metrics

Run `python -m atlas.evaluate` for the current numbers; the report is committed to
`docs/eval/report.json` on every training run and includes validation cross-entropy,
perplexity, next-token accuracy and sampled completions for fixed probes.

### First measured run (16.5 minutes, 2 CPU workers)

Recorded from an end-to-end run of the full pipeline: corpus build, tokenizer training,
then 10.6 minutes of pretraining, 4.2 minutes of supervised training and 1.8 minutes of
fine-tuning. 1.31M tokens processed, 318 optimiser steps total.

| Metric | Pretrain split | SFT split |
| --- | --- | --- |
| validation cross-entropy | 7.84 | 8.14 |
| validation perplexity | 2550 | 3436 |
| next-token accuracy | 15.5% | 10.4% |

Learning curves from that run, in order: training cross-entropy fell from 8.98 at step 10
to 7.89 by the end of pretraining; the direction contrastive loss fell from 1.20 to 0.05,
confirming that the geometric relation objective converges quickly; the mass calibration
loss fell from 0.65 to 0.34. Uniform guessing over an 8192-token vocabulary corresponds to
cross-entropy 9.01, so 7.84 means the field has learned real structure but is still far
from usable as a knowledge source.

Sample completions from the fine-tuned checkpoint, greedy-ish sampling on fixed probes:

```
What is the capital of France?          -> +,
Write a short poem about the ocean.     -> has Answer for one - that what =.
                                           has for of it the and because, been
Complete 2, 4, 8, 16,                   -> for of + = for and are - then was it
```

The vocabulary, word boundaries and fragments of the instruction-following format are
present. Coherent answers are not, and the model card should not be read as claiming
otherwise. Closing that gap needs orders of magnitude more compute than a preview run.

## Known limitations

- Output is frequently ungrammatical. This is expected at this training budget.
- The bidirectional correction pass can change a word that was already acceptable, because
  it optimises a different objective than the left-to-right draft.
- The browser runtime is CPU JavaScript: prompt prefill costs roughly 40 ms per token, so a
  long conversation takes seconds to re-read. Context is capped at 176 tokens on the page
  for this reason.
- Mass calibration is trained against a fixed 48-token horizon, so salience estimates are
  only meaningful within that horizon.
