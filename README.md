# ATLAS-1-Preview

A language model built from scratch around one idea: **a sentence is not a sequence of
symbols, it is a configuration of a particle field.**

Every subword token becomes a particle with a position, a direction, a size and a shape.
Generation is what happens when a new particle is fired into the field and the field
settles. Nothing about that pipeline is imported from an existing architecture — the
tokenizer, the field dynamics, the loss functions, the trainer and the browser inference
engine are all in this repository.

```
prompt particles ──▶ field relaxation ──▶ mass readout ──▶ next particle
                          ▲                                      │
                          └────────── the field remembers ────────┘
```

- **Live demo**: the chat page in `docs/` runs the model entirely in your browser. No server, no API, no keys.
- **Weights**: refreshed by GitHub Actions, committed to `docs/model/`, served by GitHub Pages.
- **Training**: `torchrun` over multiple CPU workers, staged pretraining → supervised → fine-tuning.
- **Thinking modes**: quick, light, moderate, high and max. The two heaviest modes write a reasoning trace before the answer.
- **Self-tuning**: every particle carries its own relaxation rate, and the optimiser adapts its own learning rate and gradient clip during training.

## The idea in one paragraph

A token particle carries a 256-dimensional position `x`, a unit direction `u`, a size `s`
whose sigmoid is the probability that the token is or will be mentioned, a 32-dimensional
shape `a` describing its grammatical and semantic attributes, and a soft membership `α`
over four latent regions of dimension 32, 64, 128 and 256. Positions and directions encode
relations: two particles that should influence each other are pulled close and aligned.
Size encodes salience, which is what keeps a topic alive across a long conversation.
Shape encodes what kind of thing the particle is. Because different regions have different
dimensionality, the field can represent coarse relational structure and fine attribute
structure at the same time without forcing one resolution on everything.

## Quick start (local)

```bash
pip install -r requirements.txt
python -m atlas.data --out data --max-tokens 2000000 --no-web
python -m atlas.train --data data --out runs/local --minutes 3 --batch-size 4
python -m http.server -d docs 8000   # open http://localhost:8000
```

The page reads `docs/model/`, so a local training run with `--export-dir docs/model` is
enough to chat with your own checkpoint.

## What is where

| Path | Purpose |
| --- | --- |
| `atlas/bpe.py` | byte-level BPE trainer and encoder, written from scratch |
| `atlas/corpus.py` | corpus builder: Gutenberg text plus generated reasoning, factual and creative material |
| `atlas/data.py` | packs token streams into training blocks with loss masks |
| `atlas/model.py` | the particle field: dynamics, readout, and all training losses |
| `atlas/train.py` | staged trainer with DDP, checkpointing and periodic export |
| `atlas/export.py` | float16 export consumed by the browser |
| `atlas/evaluate.py` | validation metrics and sampled completions |
| `docs/atlas-engine.js` | the same field implemented again in JavaScript, verified against PyTorch |
| `docs/app.js` | chat interface and live particle visualisation |
| `tests/parity.py` | numerical parity between PyTorch and the browser engine |

## Training

Training is a curriculum over one field, not three separate models:

1. **Pretraining** — next-token prediction over general text with a bidirectional denoising
   objective mixed in, which is what teaches the field to fill in gaps rather than only
   march forward.
2. **Supervised** — the same objectives on instruction/response pairs, so the field learns
   the shape of an answer.
3. **Fine-tuning** — a low learning rate pass on the same data with a higher denoising
   rate, which is where the correction behaviour sharpens.

Each stage resumes from the previous stage's checkpoint, so a training budget can be
spread across many short CI jobs. The workflow restores from the Actions cache, trains for
the requested number of minutes, exports, commits the weights and redeploys the page.

## Thinking modes

Each reply is conditioned on a mode token, so the field learns one generative distribution
with different depths of deliberation rather than several separate models:

| Mode | Behaviour |
| --- | --- |
| `quick` | answer immediately, no deliberation |
| `light` | one short pass, minimal reasoning |
| `moderate` | the field decides how much internal structure to spend |
| `high` | must write a reasoning trace inside ` thinking ... </think>` before answering |
| `max` | same, with the longest trace budget |

Because the trace is produced by the same field and then re-read bidirectionally before the
answer is finalised, the model can correct its own intermediate steps. In the browser the
trace is shown in a collapsed reasoning box above the answer.

## Self-correction

The model is bidirectional. After drafting a reply token by token, it re-runs the field
over the whole reply with full context in both directions, and wherever the bidirectional
field disagrees with the draft, low-confidence positions are replaced with the corrected
token. Positions belonging to the prompt are never touched. This is a real second pass
through the same weights, not a prompt trick.

## Honest limits

This is a preview trained for minutes on a CPU, on a corpus measured in megabytes. In the
first measured 16-minute run it reached validation cross-entropy 7.84, down from 9.01 for
uniform guessing, and learned spelling, word boundaries and the shape of the chat format.
It does not produce coherent answers yet and will not reliably answer factual questions. The architecture, the training
pipeline and the browser runtime are the deliverable here; the weights are a snapshot of
an early field. See `MODEL_CARD.md` for measured numbers.

## Licence

MIT. See `LICENSE`.
