"""Adaptive Conformal Inference (ACI) over a DS3M forecast stream.

Reduced vendored copy of ``models.py`` from the reference AgACI implementation
of Zaffran et al. (2022), "Adaptive Conformal Predictions for Time Series"
(https://github.com/mzaffran/AdaptiveConformalPredictionsTimeSeries).

Only ``fit_predict_ACPs`` is retained, and only its DS3M branch: the upstream
random-forest / OLS base learners, the EnbPI wrapper and the experiment
drivers are not used by this project.  The ACI update itself (Gibbs and Candes
2021, Eq. 7) is unchanged from upstream.
"""

import numpy as np

from experiments.utils.ds3m_utils import forecast, load_ds3m_data, load_ds3m_model


def fit_predict_ACPs(X, Y, alpha, tab_gamma, basemodel, params_basemodel, train_size, args):
    """
    Rolling ACI over the DS3M test horizon, one expert per gamma in ``tab_gamma``.

    - Compute DS3M 1-step-ahead mean forecasts for the entire DS3M test tail once.
    - Run ACI on that same tail with a rolling window of length train_size=T0.
    - Calibration residuals are computed on the CAL half inside the tail window.
    - The test point is the next point right after the window.

    ``X`` is unused (kept for signature compatibility with the upstream API);
    the DS3M forecaster is driven by ``args``/``params_basemodel`` instead.
    """
    T0 = int(train_size)
    assert T0 > 1, "train_size must be > 1"
    if basemodel != "ds3m":
        raise ValueError(
            f"only the DS3M base model is supported in this reduced copy, got {basemodel!r}"
        )

    # 1) Load DS3M data/model and reuse the tail forecast computed by the caller.
    #    Every UQ method in Task 3/4 must see the *same* DS3M point forecast, so
    #    a precomputed 'forecast_result' is reused when the caller supplies one
    #    (forecast() draws MC samples and is not reproducible across calls).
    if params_basemodel is not None and 'ds' in params_basemodel:
        ds = params_basemodel['ds']
    else:
        ds = load_ds3m_data(args)

    if params_basemodel is not None and 'model' in params_basemodel:
        model = params_basemodel['model']
    else:
        model = load_ds3m_model(
            ds["directoryBest"],
            ds["x_dim"], ds["y_dim"], ds["h_dim"], ds["z_dim"],
            ds["d_dim"], ds["n_layers"], ds["learning_rate"],
            ds["device"], bidirection=ds["bidirection"],
        )

    if params_basemodel is not None and 'forecast_result' in params_basemodel:
        _, testForecast_mean, testOriginal, _, _, _, _, _ = params_basemodel['forecast_result']
    else:
        _, testForecast_mean, testOriginal, _, _, _, _, _ = forecast(
            model,
            ds["testX"], ds["testY"],
            ds["moments"], ds["d_dim"],
            ds["means"], ds["trend"],
            ds["test_len"], ds["freq"],
            ds["RawDataOriginal"],
            remove_mean=ds["remove_mean"],
            remove_residual=ds["remove_residual"],
            dataname=ds.get("dataname"),
        )

    # y_hat over the tail (T_test, D) -> keep full array for multi-dimensional target_dim
    y_hat_tail = np.asarray(testForecast_mean, dtype=float)
    if y_hat_tail.ndim == 1:
        y_hat_tail = y_hat_tail[:, None]

    # Use testOriginal for ground truth (same shape as predictions)
    y_true_tail = np.asarray(testOriginal, dtype=float)
    if y_true_tail.ndim == 1:
        y_true_tail = y_true_tail[:, None]

    test_len = int(ds["test_len"])

    # 2) Effective rolling range inside the tail: we need T0 points for TRAIN+CAL
    #    before the TEST point, so the last usable j is test_len - T0 - 1.
    test_size_eff = max(0, test_len - T0)
    if test_size_eff == 0:
        raise ValueError("test_len must be > train_size for DS3M+ACI.")

    # Pre-allocate outputs
    y_lowers = np.empty((len(tab_gamma), test_size_eff), dtype=float)
    y_uppers = np.empty((len(tab_gamma), test_size_eff), dtype=float)
    gammas = np.empty((len(tab_gamma), test_size_eff), dtype=float)
    tab_alpha_t = np.full((len(tab_gamma), test_size_eff), float(alpha), dtype=float)

    m = T0 // 2
    target_dim = int(ds["target_dim"])
    D = y_hat_tail.shape[1] if y_hat_tail.ndim > 1 else 1
    target_dim = max(0, min(target_dim, D - 1))  # Ensure target_dim is within bounds

    for j in range(test_size_eff):
        cal_lo = j + m
        cal_hi = j + 2 * m
        t_test = j + T0

        # ---- extract calibration segment ----
        y_pred_cal = y_hat_tail[cal_lo:cal_hi, :] if D > 1 else y_hat_tail[cal_lo:cal_hi].reshape(-1, 1)
        y_true_cal = y_true_tail[cal_lo:cal_hi, :]

        # ---- compute residuals for target_dim ----
        res_cal = np.abs(y_true_cal[:, target_dim] - y_pred_cal[:, target_dim])

        # ---- single test point ----
        y_pred = float(y_hat_tail[t_test, target_dim] if D > 1 else y_hat_tail[t_test])
        y_true = float(y_true_tail[t_test, target_dim])

        # ---- ACI update (Gibbs and Candes 2021, Eq. 7) ----
        for idg, gamma in enumerate(tab_gamma):
            a_t = tab_alpha_t[idg, j]
            a_t = float(np.clip(a_t, 1e-6, 1 - 1e-6))
            p = float(np.clip(1 - a_t, 1e-6, 1 - 1e-6))

            if res_cal.size == 0:
                q = 0.0
            else:
                q = float(np.quantile(res_cal, p))

            lo, up = y_pred - q, y_pred + q
            err = 1.0 - float((lo <= y_true) and (y_true <= up))

            y_lowers[idg, j] = lo
            y_uppers[idg, j] = up
            gammas[idg, j] = float(gamma)

            a_t = float(np.clip(a_t + gamma * (alpha - err), 1e-6, 1 - 1e-6))
            if j < test_size_eff - 1:
                tab_alpha_t[idg, j + 1] = a_t

    return y_lowers, y_uppers, tab_alpha_t, gammas
