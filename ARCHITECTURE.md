# Architecture

## 1. Tokens as particles

A sequence of length \(L\) is a field of \(L\) particles. Particle \(i\) has state

\[
p_i = (x_i,\; u_i,\; s_i,\; a_i,\; \alpha_i,\; g_i)
\]

| symbol | shape | meaning |
| --- | --- | --- |
| \(x_i\) | \(\mathbb{R}^{256}\) | position in latent space |
| \(u_i\) | \(S^{255}\), unit | direction: what it points at, i.e. what it relates to |
| \(s_i\) | scalar, log-mass | \(\sigma(s_i)\) is the probability the token is or will be mentioned |
| \(a_i\) | \(\mathbb{R}^{32}\) | shape: attribute signature (role, part of speech, register) |
| \(\alpha_i\) | simplex over 4 | soft membership in the four latent regions |
| \(g_i\) | \((0,1)^{256}\) | per-dimension gate: which coordinates of this particle are active |

Initial state is a learned table lookup on the token id, followed by a small projection so
that position and direction start correlated rather than random: a token's direction is
initialised from its own embedding, which is why an unseen word still enters the field
pointing somewhere sensible.

## 2. Regions of different dimension

The field is not uniform. It contains four overlapping regions with intrinsic dimension
32, 64, 128 and 256. A particle's gate \(g_i\) and membership \(\alpha_i\) decide how much
of each region it participates in. Inside a block, each region projects the particle down
to its own dimension, transforms it there, and projects back:

\[
\tilde{x}_i \;=\; x_i + \sum_{r} \alpha_{ir}\, W^{\text{out}}_r\,\phi\!\left(W^{\text{in}}_r x_i\right)
\]

Because \(W^{\text{in}}_r\) has rank equal to the region's dimension, the 32-dimensional
region can only express coarse relational structure while the 256-dimensional region can
express fine attribute detail. The softmax-mixed sum lets a particle use coarse structure
for one aspect of its meaning and fine structure for another. This is the mechanism behind
"each area can have different dimensions".

## 3. Interactions

Two particles interact through four channels, evaluated inside a local window of \(\pm 16\)
positions (causal at generation time, symmetric during correction):

\[
e_{ij} \;=\; \frac{q_i\cdot k_j}{\sqrt{h}} \;+\; \beta_u\,(u_i\cdot u_j) \;+\; \beta_s\,\sigma(s_i)\sigma(s_j) \;+\; \beta_a\,\frac{a_i\cdot a_j}{\sqrt{32}} \;+\; b_{\,i-j}
\]

The first term is learned content matching. The remaining terms are interpretable: aligned
directions mean "these belong together", comparable mass means "these are equally salient",
similar shape means "these play the same role". \(\beta_u,\beta_s,\beta_a\) are per-head
learned scalar couplings, so different heads can weight geometry differently. \(b\) is a
learned bias per relative offset.

Normalising \(w_{ij} = \mathrm{softmax}_j(e_{ij})\) gives an attention-like weight, but it is
used as a physical quantity, not as a value mixer:

- displacement of position: \(w\,z - z\), where \(z\) is the layer-normalised, gated state
- displacement of direction: \(w\,u - u\), renormalised to unit length
- displacement of mass: \(\bar{w}\,s - s\)
- displacement of shape: \(\bar{w}\,a - a\)

## 4. The mean field

Local windows cannot carry a topic across a conversation, so each particle also feels the
mass-weighted centroid of the field:

\[
g_x \;=\; \frac{\sum_j \sigma(s_j)\,z_j}{\sum_j \sigma(s_j)}, \qquad
g_u \;=\; \frac{\sum_j \sigma(s_j)\,u_j}{\sum_j \sigma(s_j)}
\]

In causal mode this is a prefix sum, computed in one pass with a cumulative sum. In
bidirectional mode it is the centroid of the whole sequence. A high-mass particle is a
topic anchor: it pulls the centroid toward itself, and every later particle is pulled
toward that centroid. That is the mechanism that keeps a conversation on subject — topic
persistence is mass, not a recurrent state.

## 5. Relaxation

All displacements are concatenated into a feature vector and mapped to a state update:

\[
\Delta = W_{\delta}\left[\,\bar v,\; \Delta z,\; \Delta u,\; \Delta a,\; \Delta s,\; g_x,\; g_u,\; \bar\sigma,\; \sigma(s_i)\,\right]
\]

\[
x \leftarrow x + \eta_x \tanh(\Delta_x), \quad
u \leftarrow \mathrm{normalise}(u + \eta_u \tanh(\Delta_u)), \quad
s \leftarrow s + \eta_s \tanh(\Delta_s), \quad
a \leftarrow a + \eta_a \tanh(\Delta_a)
\]

with \(\eta = \sigma(\cdot)\) learned per block. Two relaxation steps per block, four blocks.
The tanh bound and the damped step size are what keep the field from exploding: a particle
can be moved, but only so far per step. A residual feed-forward stage and a layer norm close
each block.

The field is deterministic given the tokens and weights. There is no sampling inside the
dynamics; stochasticity enters only at the readout.

## 6. Readout

The final position of the last particle is normalised and compared against every particle
embedding, the mass contributes a scalar bias over the vocabulary, and a low-rank channel
scores how the particle relates to the particle immediately before it:

\[
\ell_v \;=\; \frac{z_L \cdot e_v}{\sqrt{d}} \;+\; \sigma(s_L)\,c_v
\;+\; \sum_{k=1}^{r} \big(A_k\,z_L\big)\big(B_k\,e_{v-1}\big)\,C_{kv}
\]

Here \(e_{v-1}\) is the embedding of the token that preceded this position, and
\(A, B \in \mathbb{R}^{d \times r}\), \(C \in \mathbb{R}^{r \times V}\) with \(r = 24\).
That last term is the multi-token relation channel: it lets the field express facts that
depend on a pair of adjacent particles rather than on the current one alone, and it does so
in \(O(V r)\) work instead of the \(O(V r d)\) a full bilinear form would need. Without it the
only multi-token structure available was whatever the windowed dynamics could encode by
mixing positions.

The output embedding is shared with the input embedding, so a particle's identity and its
prediction come from the same geometry; the mass bias stays untied so that "how likely this
particle is to keep coming up" is a separate quantity from "what it means".

## 7. Objectives

Five losses are combined. All weights are in `atlas/config.py`.

1. **Causal next-token cross-entropy.** The base generative objective.
2. **Denoising cross-entropy.** With probability \(p\) (0.35 pretraining, 0.5 fine-tuning),
   spans of tokens are replaced with `<mask>` and the field runs bidirectionally; the
   original tokens are predicted back. This is what makes the field able to look both ways,
   and it is why correction works at inference time. Kept tokens carry a small auxiliary
   weight so the bidirectional pass stays calibrated everywhere.
3. **Mass calibration.** \(\sigma(s_i)\) is trained with binary cross-entropy against the
   indicator "this token reappears within the next 48 positions". Size therefore means
   something measurable, not just a free parameter.
4. **Direction contrastive loss.** Adjacent particles are pulled into alignment while
   particles against a rolled negative are pushed apart. Without this, direction would be
   unconstrained and would drift.
5. **Field regularisers.** A region-balance term keeps the four regions in use instead of
   collapsing onto the widest one, and a dimension-budget term keeps the gates sparse.

## 8. Generation and self-correction

Generation is a loop: encode the prompt, relax the field, read the last particle, sample,
append the sampled particle, continue. Because each new particle immediately perturbs the
field, this is genuinely autoregressive in the physical sense — the state is not a cache
that is appended to, it is a field that keeps relaxing.

Correction runs after the draft:

1. Take the drafted sequence, run the field bidirectionally over the whole thing.
2. For each position in the reply (never in the prompt), compare the bidirectional
   distribution with the drafted token.
3. Where the drafted token's probability falls below a threshold, replace it with the
   bidirectional argmax.
4. Re-measure; repeat for a small number of passes.

This lets the model go back and fix an earlier word after seeing how the sentence ended,
which is exactly the bidirectional behaviour the field was trained for in objective 2.

## 9. Why there is a second implementation in JavaScript

The browser cannot run PyTorch, so `docs/atlas-engine.js` reimplements the forward pass in
plain JavaScript over float32 views of the exported weights. Two implementations means two
chances to be wrong, so `tests/parity.py` runs both on the same random tokens and compares
tensors elementwise: causal logits, bidirectional logits, incremental decoding, and the
tokenizer. Parity is currently at the \(10^{-7}\) level, which is float32 rounding. Any
change to the model is expected to keep that test green.

The JavaScript engine caches per-layer state so that appending one token recomputes only
that token's row rather than the whole sequence. Prefill is linear in prompt length;
decoding is constant per token.
