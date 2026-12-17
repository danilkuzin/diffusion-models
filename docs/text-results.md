# Text results

Masked diffusion (MDLM) on Tiny Shakespeare, one token per character, and on TinyStories, with BPE tokens. [Evaluation](text.md#evaluation) defines the metrics. Losses are per token and are not comparable between the datasets: a TinyStories token covers about four characters.

## Tiny Shakespeare, [`configs/text/mdlm.yaml`](../configs/text/mdlm.yaml)

| Model | Val loss per character | Notes |
|---|---|---|
| Uniform over the 65 characters | 4.174 | |
| Unigram: the character frequencies | 3.309 | |
| Bigram: given the previous character | 2.453 | |
| MDLM, `best.pt` (step 30,000) | **1.5718 ± 0.0196** | An upper bound on the NLL; ± is the standard error over validation sequences |
| nanoGPT's character-level transformer | 1.47 | Context only: an autoregressive model's exact NLL, not a bound |

One run, 30,000 steps in 4 h on a T4. Data: [`eval_results_mdlm.json`](../results/eval_results_mdlm.json). The validation loss during training:

| Step | 500 | 1000 | 2000 | 5000 | 10,000 | 20,000 | 30,000 |
|---|---|---|---|---|---|---|---|
| Val loss | 3.1675 | 2.4946 | 2.1959 | 1.9497 | 1.7510 | 1.6145 | **1.5718 ± 0.0196** |

The loss is still falling at the last step, which is `best.pt`.

### Samplers

The two text samplers, [`eval_results_mdlm_<sampler>_<steps>.json`](../results/) (256 samples from `best.pt` at seed 0; a step is one model call, so the two cost the same):

| Steps | Ancestral: word validity | Entropy | Confidence: word validity | Entropy |
|---|---|---|---|---|
| 1 | 0.223 ± 0.004 | 3.287 | 0.229 ± 0.004 | 3.285 |
| 4 | 0.465 ± 0.005 | 3.246 | 0.648 ± 0.004 | 2.754 |
| 16 | 0.693 ± 0.004 | 3.270 | 0.817 ± 0.003 | 2.922 |
| 64 | 0.785 ± 0.004 | 3.260 | 0.886 ± 0.003 | 3.010 |
| 256 | 0.803 ± 0.003 | 3.265 | 0.993 ± 0.001 | 3.059 |

Real validation text (256 sequences) scores 0.947 ± 0.003 word validity and 3.332 entropy; the training text's entropy is 3.309.

From 4 steps on, the confidence sampler has the higher word validity and the lower entropy, since it prefers likely characters. At 256 steps its word validity exceeds that of real text, so a higher value is not by itself better text. The greedy variant is omitted: from all masks it always gives the same sequence.

Semi-autoregressive sampling (Nie et al. 2025, §2.4): the confidence sampler on blocks of 32 characters, left to right, the steps split evenly over the blocks ([`eval_results_mdlm_confidence_<steps>_b32.json`](../results/)):

| Steps | Blocks of 32: word validity | Entropy |
|---|---|---|
| 16 | 0.420 ± 0.004 | 2.856 |
| 64 | 0.784 ± 0.003 | 2.960 |
| 256 | 0.990 ± 0.001 | 3.067 |

Blocks are worse than the whole sequence at 16 and 64 steps, where a step reveals neighbouring characters. At 256 they are not distinguishable from it: these rows ran on another GPU, where the whole sequence scores [0.992 ± 0.001](../results/eval_results_mdlm_confidence_256_anchor.json). With blocks of 1 (256 steps, strictly left to right), word validity is 0.864 ± 0.003 and entropy 3.198.

### Infilling

A 16-character span of 200 validation chunks, filled one character per step by the greedy confidence sampler ([`eval_results_mdlm_infill.json`](../results/eval_results_mdlm_infill.json)). Character accuracy on the span:

| Span | Both sides visible | Left side only |
|---|---|---|
| `[120, 136)` | 0.236 ± 0.011 | 0.148 ± 0.008 |
| `[240, 256)` | — | 0.136 ± 0.008 |

The text after the span adds 0.088 ± 0.011, paired over chunks.

### Samples

MDLM, ancestral sampling from `best.pt`, 256 steps, seed 0 (one of [four](../results/samples_mdlm_256_steps.txt)):

```
make the land sprength in fire you frant on
But mean, Clifford, march your night of a sist.

KING DWAR  VI:
I sight nor ove that tumble an oath the ladge force!

KING RICHARD  III:
Expect, lean the went worthy third be not shall to joy!

BUCKINGHAM:
Such k
```

At [16 steps](../results/samples_mdlm_16_steps.txt) the layout is preserved but most words are not: each step unmasks about sixteen characters, drawn independently ([samplers](text.md#samplers)).

Continuing a prompt, everything up to "friends" (`--prompt`, confidence sampler, 64 steps):

```
KING HENRY VI:
Come, cousin, sit with me awhile and tell
What news from France, and how the battle went,
And who among our friends tf the town,
That these shall have as a lord of York.
What shall we have now the war of your rage?
Seize up the walls, and ao
```

## TinyStories, [`configs/text/mdlm_tiny_stories.yaml`](../configs/text/mdlm_tiny_stories.yaml)

MDLM against the autoregressive (AR) baseline, [`configs/text/ar_tiny_stories.yaml`](../configs/text/ar_tiny_stories.yaml): the same transformer and number of steps, with a causal mask and no time input.

| Model | Val loss per token | Notes |
|---|---|---|
| Uniform over the 4096 tokens | 8.318 | |
| MDLM, `best.pt` (step 34,122) | **2.118 ± 0.019** | An upper bound on the NLL |
| AR baseline, `best.pt` (step 34,122) | **1.291 ± 0.009** | The exact NLL |

One run each, 34,122 steps: as many training tokens as one epoch. MDLM's took 1.9 h on a TITAN RTX. Data: [`eval_results_mdlm_tiny_stories_ancestral_256.json`](../results/eval_results_mdlm_tiny_stories_ancestral_256.json), [`eval_results_ar_tiny_stories.json`](../results/eval_results_ar_tiny_stories.json). The validation loss during training:

| Step | 500 | 2000 | 5000 | 10,000 | 20,000 | 30,000 | 34,122 |
|---|---|---|---|---|---|---|---|
| MDLM | 5.86 | 5.13 | 3.55 | 2.77 | 2.31 | 2.14 | 2.12 |
| AR | 2.61 | 1.84 | 1.62 | 1.50 | 1.38 | 1.30 | 1.29 |

The AR baseline is ahead by 0.83 per token. Three differences qualify the gap:

- **Bound against exact value.** MDLM's loss is an upper bound, so the gap in likelihood may be smaller.
- **Compute.** Both models see one epoch. Nie et al. (2024) report that a masked diffusion model needs about 16 times the compute of an AR model to reach a comparable validation loss.
- **Learning rate.** MDLM uses 3e-4, the better of [two values tried](text.md#the-unigram-plateau); the AR baseline uses 1e-3, the only one tried.

**Without the time input**, [`configs/text/mdlm_tiny_stories_notime.yaml`](../configs/text/mdlm_tiny_stories_notime.yaml), and otherwise the same recipe, MDLM performs similarly: in validation loss, and in word validity and entropy of ancestral samples at 256 and 32 steps ([`eval_results_mdlm_tiny_stories_notime_ancestral_<steps>.json`](../results/)).

### Samplers

256 samples of 256 steps from `best.pt`, seed 0 ([ancestral](../results/eval_results_mdlm_tiny_stories_ancestral_256.json), [confidence](../results/eval_results_mdlm_tiny_stories_confidence_256.json)):

| | Word validity |
|---|---|
| Ancestral | 0.983 ± 0.001 |
| Confidence | 0.9998 ± 0.0001 |
| Validation text (256 sequences) | 0.9994 ± 0.0002 |

Word validity does not separate the confidence sampler from real text, although its samples repeat phrases.

### Samples

Each is an excerpt of one of the two samples in its results file. Ancestral sampling invents few words, but does not keep track of the characters:

```
One day, a little girl named Mia went the park with her mom. He found a small place for a fork to wipe with her mom.
Mia asked her, "Where is this, Mommy? She found your rice!" Sue said "This is a big spoon!"
```

The confidence sampler writes fluent sentences and repeats them:

```
One day, a boy named Tim went to the park. He saw a big tree with many leaves. Tim wanted to climb the tree, but it was too high. He tried to climb the tree, but it was too high. Tim was sad.
Then, a big bird came and saw Tim. The bird said, "I can help you, Tim. You can climb the tree very high." Tim was happy. He climbed the tree and climbed up the tree.
```

## Running

Both datasets are downloaded under `--root` on first use. For TinyStories, the first run also trains the tokeniser and encodes 2.2 GB of text; both results are cached.

```bash
# Tiny Shakespeare: train MDLM, score best.pt, and sample at 256 and 16 steps
python -m ddpm.text.train -c configs/text/mdlm.yaml --root /data
python -m ddpm.text.eval -c configs/text/mdlm.yaml --root /data
python -m ddpm.text.generate -c configs/text/mdlm.yaml --root /data
python -m ddpm.text.generate -c configs/text/mdlm.yaml --root /data --num-steps 16

# Continue a prompt, and the infilling table
python -m ddpm.text.generate -c configs/text/mdlm.yaml --root /data --sampler confidence --num-steps 64 --prompt $'ROMEO:\n'
python -m ddpm.text.infill -c configs/text/mdlm.yaml --root /data

# A row of the samplers table; also --sampler ancestral, 1, 4, 16 and 256 steps, and
# --block-length 32 --tag confidence_64_b32
python -m ddpm.text.eval -c configs/text/mdlm.yaml --root /data --sampler confidence --num-steps 64 --tag confidence_64

# The AR baseline on Tiny Shakespeare; no run of it is reported
python -m ddpm.text.train -c configs/text/ar.yaml --root /data
python -m ddpm.text.eval -c configs/text/ar.yaml --root /data

# TinyStories: train and score MDLM and the AR baseline
python -m ddpm.text.train -c configs/text/mdlm_tiny_stories.yaml --root /data
python -m ddpm.text.eval -c configs/text/mdlm_tiny_stories.yaml --root /data
python -m ddpm.text.train -c configs/text/ar_tiny_stories.yaml --root /data
python -m ddpm.text.eval -c configs/text/ar_tiny_stories.yaml --root /data

# MDLM without the time input; also --num-steps 32 --tag ancestral_32, for both configs
python -m ddpm.text.train -c configs/text/mdlm_tiny_stories_notime.yaml --root /data
python -m ddpm.text.eval -c configs/text/mdlm_tiny_stories_notime.yaml --root /data --sampler ancestral --num-steps 256 --tag ancestral_256

# The TinyStories samplers table, and a prompt
python -m ddpm.text.eval -c configs/text/mdlm_tiny_stories.yaml --root /data --sampler ancestral --num-steps 256 --tag ancestral_256
python -m ddpm.text.eval -c configs/text/mdlm_tiny_stories.yaml --root /data --sampler confidence --num-steps 256 --tag confidence_256
python -m ddpm.text.generate -c configs/text/mdlm_tiny_stories.yaml --root /data --sampler confidence --num-steps 256 --prompt "Once upon a time"
```
