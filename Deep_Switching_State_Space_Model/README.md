# Vendored: Deep Switching State-Space Model (DS<sup>3</sup>M)

Vendored copy of the reference PyTorch implementation of DS<sup>3</sup>M
("Deep switching state space model for nonlinear time series forecasting with
regime switching", *International Journal of Forecasting* 42(1), 2026;
preprint: <https://arxiv.org/abs/2106.02329>).

Licence: Apache-2.0, see `LICENSE`, retained unchanged.

DS<sup>3</sup>M is the forecasting backbone of this project: it supplies the
one-step point forecasts `y_hat_t` and the discrete regime posterior
`p(d_t | y_{1:t})` that the conformal and switch-localization layers consume.

## Contents

```
src/
  DSSSMCode.py        # the DS3M model: discrete + continuous latents, RNN encoders,
                      # forward pass, multi-step forecasting, KL/likelihood losses
  utils.py            # normalization (normalize_fit / normalize_invert), dataset
                      # construction (create_dataset2), evaluation metrics
main.py               # training / reloading entry point
data/                 # the datasets used in this paper (see the top-level README)
results/checkpoints/  # trained checkpoints, one directory per dataset
```

## Training entry point

```bash
# from this directory: load an existing checkpoint
python main.py -p Toy

# retrain from scratch; the best checkpoint goes to results/checkpoints/<name>/best.tar
python main.py -p Toy --train --seed 0

# train a controlled synthetic setting by its dataset directory name
python main.py -p Toy_exp2_V1_1.0_V2_0.5_ar_mean-20_2 --train --seed 0
```

Valid `-p` values are the dataset directories under `data/`: `Toy`, `Sleep`,
`Unemployment`, `Hangzhou`, `Electricity`, `Toy_exp1` and the `Toy_exp2_*`
grid.

Forecasting draws Monte Carlo samples, so results vary slightly between runs.
The experiment scripts in `experiments/` avoid this by reading the committed
forecast caches in `cached_forecasts/` and by sharing one forecast across all
uncertainty-quantification methods.

## Differences from upstream

* Dataset loaders for `Lorenz`, `Seattle` and `Pacific` were removed, along with
  `reload_experiment.sh`, `retrain_experiment.sh` and `table_generation.py`,
  which drive those datasets and write result tables for the upstream paper.
  None of that data is distributed here.
* Upstream distributes its checkpoints as a separate download; the checkpoints
  needed to reproduce this paper are committed under `results/checkpoints/`.

The DS3M equations and runtime behavior are unchanged. Unused imports, local
variables and unreachable dataset-specific branches were removed from the
retained Python files.
