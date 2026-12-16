# Image results

Comparison of the forward processes, samplers and backbones on CIFAR-10.

## Discrete time, [`configs/image/ddpm.yaml`](../configs/image/ddpm.yaml)

| Sampler | Steps | Model calls | FID | KID | Notes |
|---|---|---|---|---|---|
| DDPM | 1000 | 1000 | **35.77 ± 0.33** | **0.0257 ± 0.0003** | The baseline; mean ± std over seeds 0–4 |
| DDPM | 1000 | 1000 | 35.88 | 0.0260 | Seed 0; the reference for every row below |
| DDIM, $\eta = 0$ | 10 | 10 | 44.09 | 0.0385 | |
| DDIM, $\eta = 0$ | 20 | 20 | 38.75 | 0.0343 | |
| DDIM, $\eta = 0$ | 50 | 50 | 36.45 | 0.0294 | FID within noise of DDPM; KID's gap is 11 seed stds |
| DDIM, $\eta = 0$ | 100 | 100 | 35.84 | 0.0262 | Matches DDPM on both metrics |
| DDIM, $\eta = 0$ | 250 | 250 | 36.07 | 0.0238 | FID ties DDPM; KID ranks DDIM better |
| DDIM, $\eta = 1$ | 50 | 50 | 39.60 | 0.0377 | 3 FID behind $\eta = 0$ |
| DDIM, $\eta = 1$ | 100 | 100 | 35.93 | 0.0322 | Ties $\eta = 0$ on FID, not on KID |

## VP SDE, [`configs/image/vpsde.yaml`](../configs/image/vpsde.yaml)

| Sampler | Steps | Model calls | FID | KID | Notes |
|---|---|---|---|---|---|
| Probability-flow ODE | 10 | 10 | 172.41 | 0.1812 | DDIM at 10 steps: 44.09 |
| Probability-flow ODE | 20 | 20 | 88.74 | 0.0804 | |
| Probability-flow ODE | 50 | 50 | 50.82 | 0.0383 | |
| Probability-flow ODE | 100 | 100 | 42.66 | 0.0301 | |
| Probability-flow ODE | 1000 | 1000 | **37.60** | **0.0262** | The best VP row: 1.7 FID behind DDPM, KID tied |
| Euler–Maruyama | 100 | 100 | 68.79 | 0.0579 | The SDE degrades far faster than the ODE |
| Euler–Maruyama | 1000 | 1000 | 39.15 | 0.0290 | 1.55 FID behind the ODE at the same calls |
| Predictor–corrector | 500 | 1000 | 39.27 | 0.0279 | Ties Euler–Maruyama at the same calls |

## Rectified flow, [`configs/image/flow.yaml`](../configs/image/flow.yaml)

| Sampler | Steps | Model calls | FID | KID | Notes |
|---|---|---|---|---|---|
| Euler | 1 | 1 | 392.06 | 0.4382 | One step maps the noise to the predicted data mean |
| Euler | 2 | 2 | 198.30 | 0.2011 | |
| Euler | 5 | 5 | 67.63 | 0.0691 | |
| Euler | 10 | 10 | 48.68 | 0.0495 | The VP ODE at 10 steps: 172.41; DDIM: 44.09 |
| Euler | 20 | 20 | 42.29 | 0.0405 | |
| Euler | 50 | 50 | 38.97 | 0.0339 | |
| Euler | 100 | 100 | 37.97 | 0.0311 | FID within noise of 1000 steps, KID not; DDIM at 100: 35.84 |
| Euler | 1000 | 1000 | **37.34** | **0.0284** | The best flow row: 1.46 FID behind DDPM; ties the VP ODE on FID, not on KID |

## EMA against raw weights, [`configs/image/ddpm.yaml`](../configs/image/ddpm.yaml)

DDIM, $\eta = 0$, 100 steps, on three checkpoints of one run. Checkpoint 199 is the last, the other tables' epoch 200.

| Checkpoint | EMA FID | EMA KID | Raw FID | Raw KID | Raw − EMA, FID |
|---|---|---|---|---|---|
| 190 | 35.83 | 0.0261 | 41.70 | 0.0305 | +5.87 |
| 195 | 35.58 | 0.0262 | 48.27 | 0.0360 | +12.69 |
| 199 | 35.67 | 0.0261 | 38.94 | 0.0281 | +3.27 |

EMA scores better at every checkpoint on both metrics. Its scores span 0.25 FID, under the seed std; the raw scores span 9.33, so a single raw checkpoint is not representative.

## UNet against DiT, [`configs/image/dit.yaml`](../configs/image/dit.yaml)

DiT has 765K parameters to the UNet's 770K, on the recipe tuned for the UNet.

| Sampler | Steps | Model calls | UNet FID | UNet KID | DiT FID | DiT KID |
|---|---|---|---|---|---|---|
| DDIM, $\eta = 0$ | 10 | 10 | 44.09 | 0.0385 | 53.48 | 0.0500 |
| DDIM, $\eta = 0$ | 50 | 50 | 36.45 | 0.0294 | 45.45 | 0.0397 |
| DDIM, $\eta = 0$ | 100 | 100 | 35.67 | 0.0261 | 44.72 | 0.0374 |
| DDPM | 1000 | 1000 | 35.36 | 0.0255 | 46.24 | 0.0351 |

The UNet leads by 9–11 FID at every step count, and DiT takes 2.0× its time per model call. This compares the two on one recipe, not each at its best: DiT's was not tuned. Within DiT, FID ranks DDIM at 100 steps ahead of DDPM, and KID ranks them the other way.

## Classifier-free guidance, [`configs/image/ddpm.yaml`](../configs/image/ddpm.yaml)

The same UNet with a class embedding (771K parameters), trained with `--omega 3 --run-name ddpm_cfg`. DDIM, $\eta = 0$, 100 steps, with two model calls per step at every $\omega$.

| $\omega$ | Steps | Model calls | FID | KID | Notes |
|---|---|---|---|---|---|
| No labels | 100 | 100 | 35.67 | 0.0261 | The unguided UNet, for reference |
| 0 | 100 | 200 | 39.65 | 0.0311 | The unconditional path alone |
| 1 | 100 | 200 | 32.38 | 0.0238 | The conditional path alone |
| 3 | 100 | 200 | **18.98** | **0.0064** | The best row of the sweep; the grid is coarse |
| 5 | 100 | 200 | 24.72 | 0.0065 | 5.74 FID behind $\omega = 3$; KID tied |

## Notes on the image tables

- **Protocol.** EMA weights at epoch 200, unless a table says otherwise; 12,800 samples against all 50,000 training images. FID at this size ranks runs in this repo and does not compare with published numbers. For scale, the test split scores 3.15 and pure noise 451 ([calibration](evaluation.md#calibration)).
- **Noise.** Over the DDPM baseline's sampling seeds, FID's std is 0.33 and KID's 0.0003, so a FID gap under about 0.7 is not a result. The other runs' own noise was not measured.
- **Second GPU.** The EMA, DiT and guidance tables ran on another GPU, with their UNet references scored there (DDIM at 100 steps 35.67, DDPM 35.36). The UNet's 10- and 50-step rows are the first table's.
- **Between the first three tables**, the network and recipe are the same, but the forward process, the target and the schedule differ: VP's $\beta$ is linear, the baseline's schedule cosine. The hyperparameters were tuned on the discrete UNet only.
- **Cost** is model calls: predictor–corrector and guidance make two per step. DDPM's 1000 calls took 70–85 minutes on Colab, and 21 on the second GPU.
- **Data:** the baseline's five files and one `compare_*.json` per run, in [`results/`](../results/).

## Running

The seed-0 rows come from one `ddpm.image.compare` run per table ([evaluation](evaluation.md#the-image-tables-runs)). The checkpoints, the baseline row and the FID scale:

```bash
# Train the five checkpoints
python -m ddpm.image.train -c configs/image/ddpm.yaml --root /data
python -m ddpm.image.train -c configs/image/vpsde.yaml --root /data
python -m ddpm.image.train -c configs/image/flow.yaml --root /data
python -m ddpm.image.train -c configs/image/dit.yaml --root /data
python -m ddpm.image.train -c configs/image/ddpm.yaml --root /data --omega 3 --run-name ddpm_cfg

# Build the memorisation check's feature bank, once, before any eval
python -m scripts.precompute_features -c configs/image/ddpm.yaml --root /data

# The baseline row: seeds 0-4
python -m ddpm.image.eval -c configs/image/ddpm.yaml --root /data --seeds 0-4

# The FID scale
python -m scripts.calibrate_fid -c configs/image/ddpm.yaml --root /data
```
