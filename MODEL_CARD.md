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

## Known limitations

- Output is frequently ungrammatical. This is expected at this training budget.
- The bidirectional correction pass can change a word that was already acceptable, because
  it optimises a different objective than the left-to-right draft.
- The browser runtime is CPU JavaScript: prompt prefill costs roughly 40 ms per token, so a
  long conversation takes seconds to re-read. Context is capped at 176 tokens on the page
  for this reason.
- Mass calibration is trained against a fixed 48-token horizon, so salience estimates are
  only meaningful within that horizon.
