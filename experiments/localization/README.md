# Bayesian and Conformal Prediction Mini Demos

This directory contains four small, self-contained Python scripts using simple
synthetic data. They are intended as pedagogical demos for studying connections
between Bayesian inference and conformal prediction.

Dependencies:

```bash
numpy matplotlib
```

No PyMC, Stan, PyTorch, TensorFlow, JAX, or other heavy frameworks are used.

## How to Run

From this directory:

```bash
python demo_1_bayesian_split_cp.py
python demo_2_conformal_bayesian_computation.py
python demo_3_conformal_as_bayes_quadrature.py
python demo_4_conformalized_bayesian_inference.py
```

If your system does not provide `python`, use `python3` with the same commands.

Each script prints key numerical results and saves one PNG figure in this
directory.

## Demo 1: Bayesian Split Conformal Prediction

File: `demo_1_bayesian_split_cp.py`

Corresponds to Procedure II from "The Interplay Between Bayesian Inference and
Conformal Prediction." The script fits closed-form Bayesian linear regression
with polynomial features `[1, x, x^2]` to synthetic data:

```text
x ~ Uniform(-3, 3)
y = x^2 + Normal(0, 1)
```

It compares ordinary Bayesian predictive intervals with split conformal
intervals built from calibration residual scores. The conformal quantile uses
the exact order statistic rather than interpolated quantiles.

Expected output:

- Bayesian and conformalized coverage on held-out test data
- Average interval widths
- Saved figure: `demo_1_bayesian_split_cp.png`

## Demo 2: Conformal Bayesian Computation

File: `demo_2_conformal_bayesian_computation.py`

Corresponds to Fong and Holmes, "Conformal Bayesian Computation." The model is
a conjugate Bayesian normal-mean problem:

```text
y_i ~ Normal(theta, sigma^2)
theta ~ Normal(0, tau^2)
```

The script predicts a future scalar `y_new` using full conformal Bayes in two
ways:

- Naive full conformal Bayes: recompute the augmented posterior for every
  candidate value on a grid.
- Add-One-In importance sampling: fit once, draw posterior samples, and
  reweight those samples by `p(y_candidate | theta)`.

Expected output:

- Bayesian predictive interval
- Naive full conformal Bayes interval
- AOI full conformal Bayes interval
- Runtime comparison
- Small repeated-trial coverage check
- Saved figure: `demo_2_conformal_bayesian_computation.png`

## Demo 3: Conformal Prediction as Bayesian Quadrature

File: `demo_3_conformal_as_bayes_quadrature.py`

Corresponds to the Bayesian quadrature view of conformal prediction. The script
generates calibration scores directly and defines losses:

```text
loss_i(lambda) = 1{score_i > lambda}
score_i ~ Uniform(0, 1)
```

For each `lambda`, it samples a distribution over expected loss using
Dirichlet quantile spacings with one extra worst-case loss. It compares:

- Standard conformal risk control using only `E[L_plus] <= alpha`
- A conservative Bayesian-quadrature-style rule requiring
  `P(L_plus <= alpha) >= beta`

Expected output:

- Selected lambda by the CRC rule
- Selected lambda by the BQ-style rule
- True risk under the known Uniform score distribution
- Saved figure: `demo_3_conformal_as_bayes_quadrature.png`

## Demo 4: Conformalized Bayesian Inference

File: `demo_4_conformalized_bayesian_inference.py`

Corresponds to "Conformalized Bayesian Inference, with Applications to Random
Partition Models," but uses a simple Euclidean parameter space instead of a
partition space. Posterior samples come from:

```text
theta ~ 0.5 N([-2, 0], I) + 0.5 N([2, 0], I)
```

The script splits posterior Monte Carlo samples into training, calibration, and
held-out sets. It uses a KDE-like pseudo-density score, chooses a pseudo-MAP
sample, and builds a conformal credible region in parameter space.

Expected output:

- Pseudo-MAP estimate
- Conformal score threshold
- Approximate held-out posterior coverage
- Number and locations of detected modes
- Saved figure: `demo_4_conformalized_bayesian_inference.png`

## Conceptual Differences

```text
Demo 1: Bayesian predictor + split conformal residual calibration
Demo 2: Full conformal Bayes + add-one-in reweighting to avoid repeated Bayesian refits
Demo 3: Bayesian quadrature view of conformal risk/loss
Demo 4: Conformal inference on posterior samples / parameter space
```
