# Text diffusion

A masked diffusion language model (MDLM, Sahoo et al. 2024) and an autoregressive (AR) baseline on the same transformer, trained on Tiny Shakespeare, one token per character, and on TinyStories, with byte-level BPE tokens. The tables and samples are in [text results](text-results.md).

## Data

| | Tiny Shakespeare | TinyStories V2 |
|---|---|---|
| Text | 1M characters | 2.2 GB of short stories written by GPT-4 (Eldan & Li 2023) |
| Token | One character | Byte-level BPE (Sennrich et al. 2016; Radford et al. 2019), about 4 bytes |
| Vocabulary, $V$ | 65 | 4096 |
| Training tokens | The first 90% | 559M |
| Validation | The last 10% | 1,024 sequences from the separate validation file |

The BPE merges are learnt from the training file only. Every story ends with `<|endoftext|>`, which is a single token. A training sequence is a random crop of the text, so it can start inside one story and end inside another.

Checkpoints do not store the vocabulary. Tiny Shakespeare's is rebuilt from the text; the BPE tokeniser is saved as a JSON file under `--root`, and a checkpoint is valid only with the file it was trained with.

## Model

The network $x_\theta(z_t, t)$ maps a partly masked sequence $z_t$, of shape $(B, L)$, and a time $t$, of shape $(B,)$ and in $[t_\text{min}, 1]$, to logits for the clean tokens, of shape $(B, L, V)$. [MASK] is an extra token id, $V$. The AR baseline is the same network with a causal attention mask and no time input.

The time input is optional: the best prediction depends only on the visible tokens (Ou et al. 2024; Zheng et al. 2024). [`mdlm_tiny_stories_notime.yaml`](../configs/text/mdlm_tiny_stories_notime.yaml) trains the same network without it, as in LLaDA (Nie et al. 2025).

It is a DiT (Peebles & Xie 2023), the same for both datasets:

| | |
|---|---|
| Parameters | 16.6M on Tiny Shakespeare; 19.7M on TinyStories, for the larger vocabulary |
| Context | 256 tokens |
| Width, depth, heads | 384, 6, 6 |
| Attention | Bidirectional for MDLM, causal for AR |
| Conditioning | adaLN on Fourier features of $t$ (Tancik et al. 2020); without the time input, learned constants |

The size follows nanoGPT's character-level Shakespeare model. The one deviation from DiT: the gates start at 0.5 rather than 0 ([below](#the-unigram-plateau)).

## Forward process and loss

Each position is masked independently, with $\alpha_t = 1 - t$:

$$q(z_t^\ell \mid x^\ell) = \alpha_t\, \mathbb 1[z_t^\ell = x^\ell] + (1 - \alpha_t)\, \mathbb 1[z_t^\ell = \text{mask}].$$

Reverse step from $t$ to $s < t$: an unmasked position is copied; a masked one is unmasked with probability

$$\frac{\alpha_s - \alpha_t}{1 - \alpha_t} = \frac{t - s}{t},$$

to a draw from $x_\theta$, and otherwise stays masked.

Training minimises the continuous-time NELBO under the SUBS parameterisation (Sahoo et al. 2024), whose weight is $-\alpha_t' / (1 - \alpha_t) = 1/t$:

$$\mathcal L(x) = \frac1L\, \mathbb E_{t \sim U(0, 1]}\, \mathbb E_{z_t \sim q(\cdot \mid x)} \left[\frac1t \sum_{\ell:\ z_t^\ell = \text{mask}} -\log x_\theta^\ell(x^\ell)\right] \;\ge\; -\frac1L \log p_\theta(x).$$

The bound can also be estimated by the number of masked tokens $n$ instead of the time (Nie et al. 2025, Eq. 14; Zheng et al. 2024, Proposition 3.1). The sum over the masked positions is the same; the differences are:

| | By time | By count |
|---|---|---|
| Drawn per sequence | $t$, uniform on $(0, 1]$ | $n$, uniform on $1, \dots, L$ |
| Masked | Each token with probability $t$ | Exactly $n$ tokens, chosen uniformly |
| Weight | $1/t$ | $L/n$ |
| Time given to the network | $t$ | $n/L$ |
| Used in | Training and evaluation | Evaluation |
| Code | `MDLMObjective` | `MDLMCountObjective` |

Without the time input, both have the same expected value.

The AR baseline minimises the exact next-token NLL:

$$\mathcal L_\text{AR}(x) = -\frac{1}{L - 1} \sum_{i=1}^{L-1} \log p_\theta(x_i \mid x_{<i}).$$

## Samplers

Both samplers start from a fully masked sequence, or from a prompt followed by masks, and call the model once per step.

**Ancestral** (Sahoo et al. 2024) applies the reverse step $N$ times, on the grid $t = 1, \frac{N-1}{N}, \dots, 0$. Positions unmasked in the same step are drawn independently, so sample quality falls as $N$ decreases: compare the [256-step](../results/samples_mdlm_256_steps.txt) and [16-step](../results/samples_mdlm_16_steps.txt) samples.

**Confidence** (Chang et al. 2022; Nie et al. 2025, §2.4) draws a candidate for every masked position and keeps the most probable ones, the same number at each step up to rounding. The order depends on the model's output, so the result is not a sample from $p_\theta$. Two variants:

- **Greedy:** the candidate is the most probable token instead of a draw.
- **Blocks** (`--block-length`): the sequence is filled block by block, left to right, with the steps split evenly over the blocks.

The AR baseline has no sampler.

## Training

AdamW with a cosine learning-rate schedule and no dropout, on batches of 64 sequences. The checkpoint with the lowest validation loss is kept as `best.pt`.

| | Steps | Learning rate | Time |
|---|---|---|---|
| Tiny Shakespeare, MDLM | 30,000 | 1e-3 | 4 h on a T4 |
| TinyStories, MDLM | 34,122, one epoch | 3e-4 | 1.9 h on a TITAN RTX |
| TinyStories, AR | 34,122, one epoch | 1e-3 | 1.9 h on a TITAN RTX |

## The unigram plateau

MDLM's training can stay at the unigram entropy: the loss of a model that ignores the context and predicts the token frequencies at every masked position,

$$\frac1L \cdot \frac1t \cdot tL \cdot H(X) = H(X).$$

It occurred on both datasets, and a different change removed it on each.

**Tiny Shakespeare, $H(X) = 3.309$: the gates.** With adaLN-Zero (Peebles & Xie 2023), every gate starts at 0, and training remained on the plateau. Starting the gates at 0.5 (`gate_init`) removes it. Validation loss after 2000 steps, on a smaller model and an earlier, noisier estimate:

| Gates at init | Seed 0 | Seed 1 |
|---|---|---|
| 0, adaLN-Zero | 3.275 | 3.305 |
| 0.5 | **3.159** | **3.105** |

**TinyStories: the learning rate.** With the gates at 0.5 and Tiny Shakespeare's learning rate, 1e-3, the plateau lasted about 13,000 of the 34,122 steps. At 3e-4 it ends before step 2000. Validation loss:

| Step | 500 | 2000 | 5000 | 10,000 | 20,000 | 34,122 |
|---|---|---|---|---|---|---|
| Learning rate 1e-3 | 5.89 | 5.84 | 5.82 | 5.76 | 2.82 | 2.314 ± 0.019 |
| Learning rate 3e-4 | 5.86 | 5.13 | 3.55 | 2.77 | 2.31 | **2.118 ± 0.019** |

Starting the gates at 1 instead, at a learning rate of 1e-3, did not help: the loss was still 5.79 at step 7000, where that run was stopped.

## Evaluation

**Validation loss.** `ddpm.text.eval` computes the NELBO per token on the whole validation set, averaged over 8 draws of the masking noise, ± its standard error over sequences. The noise is fixed, so every checkpoint is scored on the same draws. MDLM's value is an upper bound on its NLL; the AR baseline's is exact, over the $L - 1$ tokens that have a predecessor. For MDLM it writes both estimates, [by time and by count](#forward-process-and-loss), as `val_loss` and `val_loss_by_count`; the tables report the first.

**Samples** (`--sampler`). Both metrics are computed on the decoded text, and `<|endoftext|>` counts as a line break:

- **Word validity:** the fraction of a sample's words that occur in the training text, its first and last word excluded; ± is the standard error over samples. For TinyStories, the first 10M training tokens stand for the training text.
- **Entropy:** the unigram character entropy of all samples together, per character.

**Infilling** (`ddpm.text.infill`). A 16-token span of each validation sequence is masked and filled, one token per step, with the text after it visible or hidden. The metric is the fraction of the span's tokens recovered.

## Tests

The tests check the $1/t$ weight, since uniform predictions must score $\ln V$ per token at every $t$, and that the AR model's mask hides every later token.

## Limitations

- One run, one seed, for every model.
- The AR baseline is trained on TinyStories only, at one learning rate.
- Sample quality is measured by word validity and character entropy only; neither detects repeated phrases or an incoherent story.
- No dropout: on Tiny Shakespeare, the training loss ends about 0.25 below the validation loss.
