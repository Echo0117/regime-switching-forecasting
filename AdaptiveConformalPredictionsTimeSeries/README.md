# Vendored: Adaptive Conformal Predictions for Time Series (reduced)

Reduced vendored copy of the reference implementation accompanying
["Adaptive Conformal Predictions for Time Series"](https://arxiv.org/abs/2202.07282)
(Zaffran, Féron, Goude, Josse and Dieuleveut, ICML 2022).

Upstream project: <https://github.com/mzaffran/AdaptiveConformalPredictionsTimeSeries>
(MIT, see `LICENSE`, which is retained unchanged).

## What is kept

Only `models.py::fit_predict_ACPs` — the rolling Adaptive Conformal Inference
loop that produces one interval expert per learning rate `gamma`. It is used by
`experiments/utils/acp_utils.py` to build the ACI experts that AgACI then
aggregates.

## What was removed, and why

Everything not reachable from `fit_predict_ACPs` in this project:

| Removed | Reason |
|---------|--------|
| `models.py::fit_predict` | Drives upstream benchmark methods not called by this project. |
| `models.py::run_experiments*`, `run_multiple_gamma_ACP*` | Upstream experiment drivers and result caching. |
| `files.py` | Result-pickle naming/IO helpers used only by those drivers. |
| `enbpi/` | Utilities not reached by the retained ACI expert loop. EnbPI is implemented in `experiments/utils/acp_utils.py`. |
| RF / OLS branches of `fit_predict_ACPs` | This project only ever calls it with `basemodel="ds3m"`. |
| `AgACI/` (R), `data/`, `data_prices/`, `plots/`, `results/`, notebooks | Upstream data and reproduction assets for a different paper. |

## Local modifications to the retained code

* The DS3M branch reuses a caller-supplied `params_basemodel['forecast_result']`
  when present, so every uncertainty-quantification method in Tasks 3 and 4 is
  calibrated against the *same* DS3M point forecast. `forecast()` draws Monte
  Carlo samples, so recomputing it per method would give each method a
  different forecast stream.
* The ACI update itself (working level `alpha_t`, Eq. 7 of Gibbs and Candes
  2021) is unchanged, other than clipping `alpha_t` to `[1e-6, 1-1e-6]` so that
  every expert interval stays finite and can be aggregated. The unprojected ACI
  telescoping bound (Eq. 8 of the paper) therefore does not transfer verbatim to
  these runs.

Bernstein Online Aggregation (BOA) is **not** taken from here: the upstream
aggregation step is R code (`opera::BOA`). It is reimplemented in Python in
`experiments/utils/acp_utils.py` (`AdaptiveBOA`).
