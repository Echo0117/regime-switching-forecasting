# Regime-Aware Forecasting with Adaptive Conformal Prediction and Switch-Localization Uncertainty

Reproducibility code for the paper. The pipeline combines a **Deep Switching
State-Space Model (DS3M)** forecaster, **Aggregated Adaptive Conformal Inference
(AgACI)** for predictive uncertainty, and a **switch-localization uncertainty**
layer that turns each detected regime boundary into a candidate set.

## What produces what

| Paper artefact | Script |
|---|---|
| **Table 1** — forecasting (RMSE / MAPE / R²: DS3M vs AR, S4, MCD, GP, CPD); Figs. 4–9 | `experiments/generate_forecasting_comparison.py` |
| **Table 3** — regime / change-point discovery (DS3M vs `ruptures` Binseg & PELT); Figs. 1–2 | `experiments/generate_task2_cpd.py` |
| **Table 2** — switch-localization coverage; Fig. 3 | `experiments/localization/regime_localization_experiment.py` and `regime_localization_gallery.py` |
| **Table 4** — uncertainty quantification (Naive, Gaussian, Split CP, ACI, EnbPI, AgACI); Figs. 10 | `experiments/generate_task3_uq.py` |
| Controlled synthetic studies; Figs. 11–13 | `experiments/generate_task4_controlled.py` |

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.10+. Everything runs on CPU; Task 1 accepts `--device cuda`/`mps`.

## Reproducing the paper

Trained DS3M checkpoints and one-step forecast caches are committed, so nothing
needs retraining. Run scripts **from the repository root unless noted below**.

```bash
# Table 1 + forecasting figures
python experiments/generate_forecasting_comparison.py

# Table 3 + regime heatmaps
python experiments/generate_task2_cpd.py

# Table 4 + coverage/width trade-off figures
python experiments/generate_task3_uq.py

# Table 2 — switch-localization coverage.  Run from the localization directory.
cd experiments/localization
python regime_localization_experiment.py     # --quick for a fast smoke test
python regime_localization_gallery.py        # Fig. 3 gallery
cd ../..

# Controlled synthetic studies
python experiments/generate_task4_controlled.py

# Unit tests
python -m unittest discover -s tests
```

Everything is written under `output/` (e.g. `output/task3_uq/task3_summary.csv`);
`output/` is gitignored. Tasks 1–3 accept `--datasets ...` to select a subset.
A missing forecast cache is regenerated from the corresponding DS3M checkpoint;
`python experiments/rebuild_cache.py` rebuilds them all up front.

## Repository layout

```
experiments/
  generate_forecasting_comparison.py   # Table 1
  generate_task2_cpd.py                # Table 3
  generate_task3_uq.py                 # Table 4
  generate_task4_controlled.py         # controlled synthetic studies
  generate_experiment2_data.py         # (optional) regenerates the AR(1) synthetic series
  rebuild_cache.py                     # regenerate DS3M forecast caches from checkpoints
  competitor_models.py                 # AR / S4 / MC-Dropout / GP / CPD baselines
  localization/                        # switch-localization layer (Table 2, Fig. 3)
  utils/                               # ds3m_utils, acp_utils (ACI/AgACI), experiments_utils
cached_forecasts/                      # DS3M one-step forecast caches (v3, committed)
Deep_Switching_State_Space_Model/      # DS3M backbone + trained checkpoints + datasets
AdaptiveConformalPredictionsTimeSeries/# reduced vendored ACI reference implementation
s4/                                    # reduced vendored S4D layer (Task 1 S4 baseline)
tests/                                 # unit tests for the conformal/aggregation layer
output/                                # all generated figures/tables/CSVs (gitignored)
```

## Datasets

Included under `Deep_Switching_State_Space_Model/data/`:

| Name | Directory | Source |
|---|---|---|
| Toy (synthetic, ground-truth regimes) | `Toy` | generated as in the DS3M reference implementation |
| Sleep (respiration) | `Sleep` | as distributed with the DS3M reference implementation |
| Unemployment (monthly US rate) | `Unemployment` | <https://fred.stlouisfed.org/series/UNRATE> |
| Electricity (French half-hourly load) | `Electricity` | Xu, Chen, Goude and Yao (2021) |
| Hangzhou (metro passenger flow) | `Hangzhou` | <https://tianchi.aliyun.com/competition/entrance/231708/> |
| Controlled synthetic (Heaviside, AR(1) variance grid) | `Toy_exp1`, `Toy_exp2_V1_*_V2_*` | `experiments/generate_experiment2_data.py` |

### The Sales series is confidential and is not distributed

The **Sales** rows of Tables 1–4 come from a proprietary weekly sales series
provided under a confidentiality agreement. The data, its trained checkpoint
and its forecast cache are **not part of the submission package and cannot be
released**, so those rows are not reproducible here and are not meant to be
re-run. The paper reports only aggregate metrics for this series for the same
reason.

The released code contains no loader or command-line path for this series. All
commands above operate only on the five included datasets. Consequently, the
released Figure 3 gallery contains five panels; the confidential Sales panel
and the Sales rows in Tables 1–4 cannot be regenerated from this package.

## Third-party code

Three upstream projects are vendored, each **reduced to the subset this project
actually executes**, each retaining its original `LICENSE`, and each with a
subdirectory `README.md` recording exactly what was kept, what was removed and
what was modified.

| Directory | Upstream project | Licence | Used for |
|---|---|---|---|
| `Deep_Switching_State_Space_Model/` | DS3M reference implementation (Xu, Peng and Chen, *Int. J. Forecasting* 2026; preprint <https://arxiv.org/abs/2106.02329>) | Apache-2.0 | forecasting backbone, latent regime inference, training entry point (`main.py`) |
| `AdaptiveConformalPredictionsTimeSeries/` | AgACI reference implementation (Zaffran et al., ICML 2022) — <https://github.com/mzaffran/AdaptiveConformalPredictionsTimeSeries> | MIT | `fit_predict_ACPs`, the rolling ACI loop that produces the per-`gamma` interval experts |
| `s4/` | `state-spaces` (Gu, Goel and Ré, ICLR 2022) — <https://github.com/state-spaces/s4> | Apache-2.0 | the minimal S4D layer used by the Task 1 **S4** baseline |

Additional third-party libraries used as dependencies (not vendored): `ruptures`
(Truong, Oudre and Vayatis 2020) for the Binseg/PELT change-point baselines,
plus NumPy, SciPy, pandas, scikit-learn, PyTorch, Matplotlib and
seaborn — see `requirements.txt`.

Code written for this paper: everything under `experiments/` and `tests/`, plus
the Python Bernstein Online Aggregation implementation in
`experiments/utils/acp_utils.py` (the upstream AgACI aggregation step is R code
calling `opera::BOA`, so it was reimplemented rather than vendored).

