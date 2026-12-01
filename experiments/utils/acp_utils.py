"""Conformal prediction layer: ACI experts, AgACI aggregation, and baselines.

Adapter around the vendored reference ACI implementation
(``AdaptiveConformalPredictionsTimeSeries``), plus the Python BOA aggregator
that turns the ACI experts into AgACI intervals.
"""

import numpy as np
from typing import Tuple, Dict

# Reference ACI implementation (Zaffran et al. 2022; see the vendored README).
from AdaptiveConformalPredictionsTimeSeries.models import fit_predict_ACPs


def conformal_quantile(residuals: np.ndarray, alpha: float) -> float:
    """Return the exact split-conformal residual order statistic.

    This is the ``ceil((n + 1) * (1 - alpha))``-th smallest residual,
    capped at the largest observed residual.  Selecting the order statistic
    directly avoids the linear interpolation used by ``numpy.quantile``.
    """
    residuals = np.asarray(residuals, dtype=float).reshape(-1)
    residuals = residuals[np.isfinite(residuals)]
    if residuals.size == 0:
        return 0.0
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between 0 and 1")
    rank = min(residuals.size, int(np.ceil((residuals.size + 1) * (1 - alpha))))
    return float(np.partition(residuals, rank - 1)[rank - 1])

# ---------------------------------------------------------------------------
# Adaptive (parameter-free) Bernstein Online Aggregation for AgACI.
#
# Implements the second-order, per-expert BOA update (Wintenberger 2017;
# opera::BOA) used to aggregate the lower and upper ACI quantile experts
# online and independently, with prediction performed before each outcome is
# observed. This is the AgACI of Zaffran et al. (2022), Eq. (10): the learning
# rate is calibrated from the data (no manual rate selection).
# ---------------------------------------------------------------------------

def _pinball_gradient(y_true: float, prediction: float, tau: float) -> float:
    return float(-tau if y_true - prediction >= 0 else 1.0 - tau)


class AdaptiveBOA:
    """Second-order Bernstein online aggregation with per-expert rates."""

    def __init__(self, n_experts: int):
        if n_experts < 1:
            raise ValueError("n_experts must be positive")
        self.n_experts = n_experts
        self.prior = np.full(n_experts, 1.0 / n_experts)
        self.weights = self.prior.copy()
        self.regularized_regret = np.zeros(n_experts)
        self.variance = np.zeros(n_experts)
        self.regret_bound = np.full(n_experts, 2.0 ** -20)
        self.learning_rates = np.ones(n_experts)

    def predict(self, expert_predictions: np.ndarray) -> float:
        predictions = np.asarray(expert_predictions, dtype=float)
        if predictions.shape != (self.n_experts,):
            raise ValueError(
                f"expected {self.n_experts} expert predictions, got {predictions.shape}"
            )
        return float(self.weights @ predictions)

    def update(self, y_true: float, expert_predictions: np.ndarray, tau: float) -> None:
        predictions = np.asarray(expert_predictions, dtype=float)
        aggregate = self.predict(predictions)
        gradient = _pinball_gradient(y_true, aggregate, tau)
        regrets = gradient * (aggregate - predictions)

        self.regret_bound = np.maximum(self.regret_bound, np.abs(regrets))
        dyadic_bound = 2.0 ** np.ceil(np.log2(self.regret_bound))
        self.variance += regrets ** 2

        variance_rates = np.full(self.n_experts, np.inf)
        positive = self.variance > 0
        variance_rates[positive] = np.sqrt(
            np.log(1.0 / self.prior[positive]) / self.variance[positive]
        )
        self.learning_rates = np.minimum(1.0 / dyadic_bound, variance_rates)

        self.regularized_regret += 0.5 * (
            regrets
            - self.learning_rates * regrets ** 2
            + dyadic_bound * (self.learning_rates * regrets > 0.5)
        )

        log_weights = (
            np.log(self.learning_rates)
            + np.log(self.prior)
            + self.learning_rates * self.regularized_regret
        )
        log_weights -= np.max(log_weights)
        self.weights = np.exp(log_weights)
        self.weights /= np.sum(self.weights)


def _aggregate_quantile_experts(experts, y_true, tau):
    experts = np.asarray(experts, dtype=float)
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    if experts.ndim != 2:
        raise ValueError("experts must have shape (n_experts, n_times)")
    if experts.shape[1] != y_true.size:
        raise ValueError("experts and y_true must have the same time dimension")
    if not 0.0 < tau < 1.0:
        raise ValueError("tau must lie strictly between zero and one")

    aggregator = AdaptiveBOA(experts.shape[0])
    predictions = np.empty(y_true.size)
    weight_history = np.empty((y_true.size, experts.shape[0]))

    for step, outcome in enumerate(y_true):
        current_experts = experts[:, step]
        weight_history[step] = aggregator.weights
        predictions[step] = aggregator.predict(current_experts)
        aggregator.update(outcome, current_experts, tau)

    return predictions, weight_history


def run_agaci_boa(lower_experts, upper_experts, y_true, alpha: float = 0.1) -> Dict:
    """Aggregate ACI bounds with independent adaptive (Bernstein) BOA forecasters."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie strictly between zero and one")

    lower, weights_lower = _aggregate_quantile_experts(lower_experts, y_true, alpha / 2.0)
    upper, weights_upper = _aggregate_quantile_experts(upper_experts, y_true, 1.0 - alpha / 2.0)

    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    covered = (y_true >= lower) & (y_true <= upper)
    lengths = upper - lower
    return {
        "lower": lower,
        "upper": upper,
        "weights_lower": weights_lower,
        "weights_upper": weights_upper,
        "coverage": float(np.mean(covered)),
        "median_length": float(np.median(lengths)),
        "lengths": lengths,
        "covered": covered,
    }


def aci_intervals(
    X: np.ndarray,            # (N, D) features, time-major
    y: np.ndarray,            # (N,) targets
    # alpha: float,                 # miscoverage, e.g. 0.1 for 90% PI
    # tab_gamma: list[float] = [0.005, 0.01, 0.02, 0.05],                 # ACI step
    basemodel: str = "ds3m",      # "RF" or "OLS" 
    params_basemodel: Dict = None,
    # train_size: int = 100,   # T0
    args = None

) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Call ORIGINAL ACI (fit_predict) and convert outputs into:
      y_hat_seg : (N - train_size,) center predictions from RF/OLS
      lo_r      : zeros of shape (N - train_size,)
      up_r      : half-widths q_t from ORIGINAL ACI (upper-lower)/2

    Notes
    -----
    - The original implementation expects X as (d, n), columns=time.
    - Center = (lower + upper)/2 is the original ACI’s mean-regressor center,
      not your DS3M center. If you want DS3M as center, you can still use
      'up_r' from here and replace 'y_hat_seg' with your external predictions.
    """
    y_lowers, y_uppers, tab_alpha_t, gammas = fit_predict_ACPs(X, y, args.alpha, args.tab_gamma, basemodel, params_basemodel, args.aci_train_size, args)

    return y_lowers, y_uppers, tab_alpha_t, gammas


def agaci_intervals(
    X: np.ndarray,
    y: np.ndarray,
    basemodel: str = "ds3m",
    params_basemodel: Dict = None,
    args = None
) -> Dict:
    """
    Run AgACI (Aggregated Adaptive Conformal Inference).

    First runs ACI with multiple gammas, then aggregates using BOA.

    Parameters
    ----------
    X, y : np.ndarray
        Input features and targets
    basemodel : str
        Base model type ("ds3m", "RF", "OLS")
    params_basemodel : dict
        Parameters for base model
    args : argparse.Namespace
        Arguments containing alpha, tab_gamma and aci_train_size

    Returns
    -------
    results : dict
        Dictionary with keys:
        - 'lower': Aggregated lower bounds
        - 'upper': Aggregated upper bounds
        - 'weights_lower': BOA weights for lower bounds (T, n_gammas)
        - 'weights_upper': BOA weights for upper bounds (T, n_gammas)
        - 'y_lowers_experts': Expert lower bounds (n_gammas, T)
        - 'y_uppers_experts': Expert upper bounds (n_gammas, T)
        - 'gammas': Gamma values used
        - Additional metrics
    """
    # First, run ACI with multiple gammas to get experts
    y_lowers_experts, y_uppers_experts, tab_alpha_t, gammas = fit_predict_ACPs(
        X, y, args.alpha, args.tab_gamma, basemodel, params_basemodel, args.aci_train_size, args
    )

    # Get ground truth for test period (must match the scale of expert bounds)
    test_len = y_lowers_experts.shape[1]  # test_size_eff
    T0 = int(args.aci_train_size)

    if basemodel == "ds3m":
        # IMPORTANT: Use testOriginal from forecast() — the de-normalized ground truth
        # that matches the scale of expert bounds from fit_predict_ACPs.
        # Previously this used ds["data"] which can be in a different (normalized) scale,
        # causing catastrophic coverage failure for real datasets like Hangzhou.
        from experiments.utils.ds3m_utils import load_ds3m_data, load_ds3m_model, forecast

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
            _, _, testOriginal, _, _, _, _, _ = params_basemodel['forecast_result']
        else:
            _, _, testOriginal, _, _, _, _, _ = forecast(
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

        y_true_tail = np.asarray(testOriginal, dtype=float)
        if y_true_tail.ndim == 1:
            y_true_tail = y_true_tail[:, None]

        target_dim = int(ds.get("target_dim", 0))
        D = y_true_tail.shape[1]
        target_dim = max(0, min(target_dim, D - 1))

        y_true_test = y_true_tail[T0:T0 + test_len, target_dim]
    else:
        # For RF/OLS, it's simpler
        y_full = np.asarray(y)
        if y_full.ndim > 1:
            target_dim = int(getattr(args, 'target_dim', 0))
            y_full = y_full[:, target_dim]
        y_true_test = y_full[T0:T0 + test_len]

    # AgACI aggregation: independent lower/upper aggregation via the
    # parameter-free (second-order Bernstein) BOA of Wintenberger (2017),
    # i.e. Zaffran et al. (2022) Eq. (10). The learning rate is data-calibrated,
    # so there is no manual rate to select.
    print(f"  [AgACI] experts={y_lowers_experts.shape[0]}, "
          f"T={y_lowers_experts.shape[1]}, aggregation=adaptive-BOA")
    agaci_results = run_agaci_boa(
        y_lowers_experts,
        y_uppers_experts,
        y_true_test,
        alpha=args.alpha,
    )

    # Add expert information to results
    agaci_results['y_lowers_experts'] = y_lowers_experts
    agaci_results['y_uppers_experts'] = y_uppers_experts
    agaci_results['gammas'] = gammas
    agaci_results['tab_alpha_t'] = tab_alpha_t

    return agaci_results


def run_other_cp_methods(
    X: np.ndarray,
    y: np.ndarray,
    methods=('Gaussian', 'CP', 'EnbPI'),
    basemodel: str = "ds3m",
    params_basemodel: Dict = None,
    args = None
) -> Dict:
    """
    Run other conformal prediction methods for comparison.

    Parameters
    ----------
    X, y : np.ndarray
        Input features and targets
    methods : list of str
        List of methods to run. Options: 'Gaussian', 'CP', 'EnbPI'.
        ``CP`` is split conformal with a fixed held-out calibration set.
        ``EnbPI`` (Xu and Xie 2021) updates its interval from a rolling window
        of the most recent ``T0`` residuals.
    basemodel : str
        Base model type. Only ``"ds3m"`` is supported.
    params_basemodel : dict
        Parameters for base model
    args : argparse.Namespace
        Arguments containing alpha, aci_train_size

    Returns
    -------
    results : dict
        Dictionary mapping method name to (lower, upper) tuple
        Each lower/upper is a 1D array of shape (test_size_eff,)
    """
    from scipy.stats import norm

    if basemodel != "ds3m":
        raise ValueError(f"only the DS3M base model is supported, got {basemodel!r}")

    from experiments.utils.ds3m_utils import load_ds3m_data, load_ds3m_model, forecast

    # Load DS3M data/model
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

    # Get forecasts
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

    # Extract predictions and ground truth
    y_hat_tail = np.asarray(testForecast_mean, dtype=float)
    if y_hat_tail.ndim == 1:
        y_hat_tail = y_hat_tail[:, None]

    y_true_tail = np.asarray(testOriginal, dtype=float)
    if y_true_tail.ndim == 1:
        y_true_tail = y_true_tail[:, None]

    # Get dimensions
    target_dim = int(ds["target_dim"])
    D = y_hat_tail.shape[1] if y_hat_tail.ndim > 1 else 1
    target_dim = max(0, min(target_dim, D - 1))

    test_len = int(ds["test_len"])
    T0 = int(args.aci_train_size)
    test_size_eff = max(0, test_len - T0)

    if test_size_eff == 0:
        raise ValueError("test_len must be > train_size for DS3M.")

    # Absolute residuals over the whole tail (target coordinate).
    col = target_dim if D > 1 else 0
    yhat_col = y_hat_tail[:, col] if y_hat_tail.ndim > 1 else y_hat_tail
    ytrue_col = y_true_tail[:, col] if y_true_tail.ndim > 1 else y_true_tail
    res_all = np.abs(ytrue_col - yhat_col)

    # Split CP (Lei et al. 2018): a FIXED held-out calibration set — the first
    # T0 residuals of the tail, which precede every test point — yields a single
    # fixed quantile applied to all test points (proper split conformal).
    q_cp_fixed = conformal_quantile(res_all[:T0], args.alpha)

    # EnbPI (Xu and Xie 2021): update the interval from a rolling window of the
    # most recent T0 residuals so it tracks the residual distribution as it drifts.
    rolling_window = T0
    z_g = norm.ppf(1 - args.alpha / 2)

    # Initialize outputs for each method
    results = {}
    for method in methods:
        y_lowers = np.empty(test_size_eff, dtype=float)
        y_uppers = np.empty(test_size_eff, dtype=float)

        for j in range(test_size_eff):
            t_test = j + T0
            y_pred = float(yhat_col[t_test])

            if method == "Gaussian":
                # Rolling residual standard deviation over the recent window.
                lo = max(0, t_test - T0)
                window = z_g * np.std(res_all[lo:t_test])

            elif method in ("CP", "SplitCP"):
                window = q_cp_fixed

            elif method == "EnbPI":
                lo = max(0, t_test - rolling_window)
                window = conformal_quantile(res_all[lo:t_test], args.alpha)

            else:
                raise ValueError(f"Unknown DS3M interval method: {method}")

            y_lowers[j] = y_pred - window
            y_uppers[j] = y_pred + window

        results[method] = (y_lowers, y_uppers)

    return results
