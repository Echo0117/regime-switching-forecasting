# Regime-Aware Forecasting with Adaptive Conformal Prediction and Switch-Localization Uncertainty

Reproducibility code for the paper. The pipeline combines a **Deep Switching
State-Space Model (DS3M)** forecaster, **Aggregated Adaptive Conformal Inference
(AgACI)** for predictive uncertainty, and a **switch-localization uncertainty**
layer that turns each detected regime boundary into a candidate set.

The evaluation is organized as four tasks:

| Task | What it produces | Script |
|------|------------------|--------|
| **Task 1 – Forecasting** | Table 1, Figs. 1 & 5–10 (RMSE / MAPE / R²; DS3M vs AR, S4, MC-Dropout, GP, CPD) | `experiments/generate_forecasting_comparison.py` |
| **Task 2 – Regime / change-point discovery** | Tables 2 & 3, Figs. 2 & 3 (DS3M vs `ruptures` Binseg/Pelt) | `experiments/generate_task2_cpd.py` |
| **Task 2B – Switch localization** | Table 4, Fig. 4 (Bayesian HPD, Raw MCP, block bootstrap, block permutation) | `experiments/localization/regime_localization_experiment.py` (+ `regime_localization_gallery.py`) |
| **Task 3 – Uncertainty quantification** | Table 5, Fig. 11 (Naive, Gaussian, Split CP, Rolling CP, ACI, AgACI) | `experiments/generate_task3_uq.py` |
| **Task 4 – Controlled synthetic** | Figs. 12–14 (Heaviside mean shift, AR(1) variance sweep) | `experiments/generate_task4_controlled.py` |

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.10+ is recommended. Everything runs on CPU; pass `--device cuda`/`mps`
where supported to use a GPU.

## Repository layout

```
experiments/
  generate_forecasting_comparison.py   # Task 1
  generate_task2_cpd.py                # Task 2
  generate_task3_uq.py                 # Task 3
  generate_task4_controlled.py         # Task 4
  generate_experiment2_data.py         # (optional) regenerates the Task 4 AR(1) synthetic series
  rebuild_cache.py                     # regenerate DS3M forecast caches from checkpoints
  competitor_models.py                 # AR / S4 / MC-Dropout / GP / CPD baselines (Task 1)
  ds3m_wrapper.py                      # thin builder around the DS3M backbone
  localization/                        # switch-localization layer (Task 2B)
  utils/                               # ds3m_utils, acp_utils (ACI/AgACI), experiments_utils
cached_forecasts/                      # DS3M one-step forecast caches (v3, committed)
Deep_Switching_State_Space_Model/      # DS3M backbone + trained checkpoints + datasets
AdaptiveConformalPredictionsTimeSeries/# AgACI / EnbPI backbone (models.py, agaci.py, enbpi/)
s4/                                    # S4 backbone used by the Task 1 S4 baseline
output/                                # all generated figures/tables/CSVs (gitignored)
```

## Reproducing the paper

Trained DS3M checkpoints and forecast caches are **committed**, so the tasks
reproduce the paper numbers without retraining. Run scripts from the repo root.

```bash
# Task 1 — forecasting (Table 1, Figs 5–10)
python experiments/generate_forecasting_comparison.py

# Task 2 — regime / change-point discovery (Tables 2 & 3, Figs 2 & 3)
python experiments/generate_task2_cpd.py

# Task 3 — uncertainty quantification (Table 5, Fig 11)
python experiments/generate_task3_uq.py

# Task 2B — switch-localization coverage (Table 4). Run from the localization dir.
cd experiments/localization
python regime_localization_experiment.py         # add --quick for a fast smoke test
python regime_localization_gallery.py            # Fig 4 gallery
cd ../..

# Task 4 — controlled synthetic studies (Figs 12–14)
python experiments/generate_task4_controlled.py
```

Outputs are written under `output/` (e.g. `output/task3_uq/task3_summary.csv`).
Each task accepts `--datasets ...` to select a subset. If a forecast cache is
missing it is transparently regenerated from the corresponding DS3M checkpoint;
you can also rebuild all caches up front with `python experiments/rebuild_cache.py`.

## Datasets

The releasable datasets are **Toy** (synthetic, with ground-truth regimes; stored
as `Toy_og`), **Sleep**, **Unemployment**, **Electricity**, and **Hangzhou**.
They ship under `Deep_Switching_State_Space_Model/data/`.

The **Pernod Ricard** sales series reported in the paper is commercially
confidential and is **not** included. The code paths for it remain (pass
`--datasets Pernod`) but require the proprietary data, checkpoint, and cache to
be supplied locally.

## Notes on reproduction

* Task 3 reports every method on the same post-calibration horizon. `SplitCP`
  uses an exact finite-sample conformal order statistic; `RollingCP` uses the
  same order statistic on a rolling residual window. It is intentionally not
  called EnbPI because the fixed-DS3M experiment does not construct the
  bootstrap/leave-one-out forecast ensemble required by EnbPI.
* ACI experts use projected working miscoverage levels so every interval stays
  finite and can be aggregated. Consequently, the original unprojected ACI
  telescoping bound should not be claimed for these experiments.
* AgACI aggregates lower and upper ACI bounds independently with the adaptive,
  second-order pinball-loss BOA update used by `opera::BOA`. Fixed-rate EWA and
  the shared interval-score variant remain available only as ablations.
* Switch-localization coverage (Table 4) is a Monte-Carlo estimate; the paper
  quotes standard errors of ≈2–5 points, so exact digits vary run to run
  (use `--n-seeds 200` to match the paper's replication count).

## Third-party code

`Deep_Switching_State_Space_Model/`, `AdaptiveConformalPredictionsTimeSeries/`,
and `s4/` are vendored copies of the DS3M, AgACI, and S4 reference
implementations, each retaining its original `LICENSE`.
