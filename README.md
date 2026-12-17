# diffusion-models

[![CI Build](https://github.com/danilkuzin/diffusion-models/actions/workflows/ci.yml/badge.svg)](https://github.com/danilkuzin/diffusion-models/actions/workflows/ci.yml)

A from-scratch PyTorch implementation of diffusion models for images and text: discrete-time DDPM and DDIM, score-based SDEs and rectified flow on CIFAR-10, and a masked diffusion language model on Tiny Shakespeare and TinyStories. The code follows the papers and their reference implementations; the aim is readability and checkable math, not production code or competitive scores.

Previous generative model repositories: [GAN](https://github.com/danilkuzin/mnist-gan) and [VAE](https://github.com/danilkuzin/mnist-vae).

- **Results:** [images](docs/image-results.md), [text](docs/text-results.md)
- **Methods:** [architecture](docs/architecture.md) of the image models, with the math the tests check; [text diffusion](docs/text.md)
- **Protocol:** [evaluation](docs/evaluation.md) with FID; [tuning](docs/tuning.md) of the image baseline

## Scope

**Images**, on CIFAR-10:

- three forward processes: discrete-time diffusion (linear and cosine schedules), score-based SDEs (VP, sub-VP and VE), and rectified flow
- their samplers: DDPM and DDIM; Euler–Maruyama, predictor–corrector and the probability-flow ODE; Euler on the flow
- UNet and DiT backbones
- EMA
- classifier-free guidance

The model has 770K parameters, about 2% of Ho et al.'s 35.7M, so that it trains on one consumer GPU or in Colab. The discrete, VP-SDE and flow runs train this same network on the same recipe. Sub-VP and VE are implemented and tested, not trained.

**Text**, on Tiny Shakespeare (characters) and TinyStories (byte-level BPE, 4096 tokens):

- a masked diffusion language model (MDLM), with or without the time input, and its bound on the likelihood
- ancestral and confidence-based sampling, the latter also block by block; prompts and infilling
- an autoregressive baseline on the same transformer, as a reference for the bound; it has no sampler

The text model has 16.6M parameters on Tiny Shakespeare (about 4 h on a T4) and 19.7M on TinyStories (about 2 h per epoch on a TITAN RTX).

## Samples

Each image run's last training preview: EMA weights at epoch 200, 1000 steps of its config's sampler, from fixed noise.

| DDPM, [`ddpm.yaml`](configs/image/ddpm.yaml) | VP SDE, Euler–Maruyama, [`vpsde.yaml`](configs/image/vpsde.yaml) | Rectified flow, Euler, [`flow.yaml`](configs/image/flow.yaml) |
|---|---|---|
| ![DDPM samples](results/samples_ddpm.png) | ![VP SDE samples](results/samples_vpsde.png) | ![Rectified-flow samples](results/samples_flow.png) |

| DiT, DDPM, [`dit.yaml`](configs/image/dit.yaml) | Guidance, $\omega = 3$, one class per row, airplane to truck |
|---|---|
| ![DiT samples](results/samples_dit.png) | ![Guided samples](results/samples_ddpm_cfg.png) |

MDLM on TinyStories, confidence sampler, 256 steps: an excerpt of one of the [two samples](results/eval_results_mdlm_tiny_stories_confidence_256.json) in its results file.

```
One day, a boy named Tim went to the park. He saw a big tree with many leaves. Tim wanted to climb the tree, but it was too high. He tried to climb the tree, but it was too high. Tim was sad.
Then, a big bird came and saw Tim. The bird said, "I can help you, Tim. You can climb the tree very high." Tim was happy. He climbed the tree and climbed up the tree.
```

MDLM on Tiny Shakespeare, ancestral sampling, 256 steps, seed 0 (one of [four](results/samples_mdlm_256_steps.txt)):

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

## Method

Every network, UNet or DiT, maps noisy images $x_t$, the time $t$ and optional class labels $y$ to a tensor of $x_t$'s shape. Discrete diffusion ($x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\, \varepsilon$) and the score SDE ($x_t = a(t)\, x_0 + s(t)\, \varepsilon$) train it to predict the noise $\varepsilon$, and rectified flow ($x_t = (1 - t)\, \varepsilon + t\, x_0$) to predict the velocity $x_0 - \varepsilon$, each with a squared error. A sampler starts from pure noise and applies the network on its own grid of times. [Architecture](docs/architecture.md) has the derivations and the figures.

The text model is a DiT over tokens: characters, or byte-level BPE. Each token is masked with probability $t$, and the network maps the partly masked sequence and $t$ to logits for the clean token at every position. It trains on the cross-entropy at the masked positions, weighted by $1/t$: MDLM's bound on the negative log-likelihood. Its ancestral sampler starts from all masks and, from $t$ to $s$, unmasks each remaining mask with probability $(t - s)/t$. [Text](docs/text.md) has the equations.

## Usage

Install PyTorch and torchvision for your platform ([pytorch.org](https://pytorch.org/get-started/locally/)) first, then `requirements.txt`, which leaves them out. Or use Docker, with the repo mounted at `/source` and a data folder at `/data`:

```bash
docker build -t diffusion-models .
docker run --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 -it --rm -v $PWD:/source -v <path_to_data_folder>:/data diffusion-models
```

Every entry point takes a config and writes its artifacts under `--root`. Datasets are downloaded there on first use. For example:

```bash
python -m ddpm.image.train -c configs/image/ddpm.yaml --root /data
python -m ddpm.text.train -c configs/text/mdlm.yaml --root /data
python -m ddpm.text.generate -c configs/text/mdlm.yaml --root /data
```

The commands behind the results are in [image results](docs/image-results.md#running) and [text results](docs/text-results.md#running). Image training also writes a preview grid to `<root>/plots/<run_name>/` at every checkpoint; the grids above are the last ones.

- **Tests:** `pytest`, on a CPU, in seconds.
- **Figures:** `make figures` redraws `docs/figures/` from the tests.

## What's next

- **Text, towards LLaDA (Nie et al. 2025):** fine-tuning on pairs of a prompt and a response.

## Papers

- Ho et al. 2020 (DDPM): training, ancestral sampling, the linear schedule.
- Song, Meng & Ermon 2021 (DDIM): the sampler.
- Song et al. 2021 (score SDE): the VP, sub-VP and VE SDEs, Euler–Maruyama, predictor–corrector and the probability-flow ODE.
- Liu et al. 2023 (rectified flow) and Lipman et al. 2023 (flow matching): the straight path and its velocity objective.
- Nichol & Dhariwal 2021: the cosine schedule.
- Ho & Salimans 2022: classifier-free guidance.
- Peebles & Xie 2023 (DiT): the transformer backbone and adaLN-Zero.
- Saharia et al. 2022: static thresholding.
- Heusel et al. 2017 (FID) and Bińkowski et al. 2018 (KID).
- Austin et al. 2021 (D3PM): discrete diffusion, and masking as an absorbing state.
- Sahoo et al. 2024 (MDLM): the masked diffusion bound, its SUBS parameterisation, and ancestral sampling.
- Chang et al. 2022 (MaskGIT) and Nie et al. 2025 (LLaDA): confidence-based sampling; the latter also for the bound by the number of masked tokens.
- Shi et al. 2024 (MD4): the bound's independence of the masking schedule.
- Ou et al. 2024 (RADD) and Zheng et al. 2024: why the time input is optional; Zheng et al. also on float32 rounding in categorical sampling.
- Kingma et al. 2021 (VDM): the low-discrepancy sampler of training times.
- Tancik et al. 2020: Fourier features, for the text model's time input.
- Nie et al. 2024 (*Scaling up Masked Diffusion Models on Text*): the compute that masked diffusion needs against an autoregressive model.
- Eldan & Li 2023: TinyStories.
- Sennrich et al. 2016: BPE for text; Radford et al. 2019 (GPT-2): its byte-level form. The implementation is Hugging Face's `tokenizers`.
- Karpathy's char-rnn (the Tiny Shakespeare corpus) and nanoGPT (its split, and the 1.47 reference).

## License

MIT
