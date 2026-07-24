"""
AgACI (Aggregated Adaptive Conformal Inference) implementation in Python.

Based on the R implementation using the opera package's BOA (Bernstein Online Aggregation).
"""

import numpy as np
from typing import Tuple, List, Optional


def pinball_loss(y_true: float, y_pred: float, tau: float) -> float:
    """
    Pinball loss (quantile loss).

    Parameters
    ----------
    y_true : float
        True value
    y_pred : float
        Predicted value
    tau : float
        Quantile level (e.g., 0.05 for lower bound, 0.95 for upper bound)

    Returns
    -------
    loss : float
        Pinball loss
    """
    error = y_true - y_pred
    return np.where(error >= 0, tau * error, (tau - 1) * error)


def pinball_loss_gradient(y_true: float, y_pred: float, tau: float) -> float:
    """
    Gradient of pinball loss with respect to y_pred.

    Returns
    -------
    gradient : float
        Gradient value
    """
    error = y_true - y_pred
    return np.where(error >= 0, -tau, -(tau - 1))


class BOA:
    """
    Bernstein Online Aggregation for expert combination.

    The default ``adaptive`` mode mirrors the second-order, per-expert update
    used by the R ``opera::BOA`` reference implementation. Other schedules are
    retained as explicit exponential-weighting ablations.

    References
    ----------
    Wintenberger, O. (2017). "Optimal learning with Bernstein online aggregation."
    Machine Learning, 106(1), 119-141.
    """

    def __init__(self, n_experts: int, learning_rate: float = 0.5, use_gradient: bool = True,
                 lr_schedule: str = 'adaptive', verbose: bool = False):
        """
        Parameters
        ----------
        n_experts : int
            Number of experts to aggregate
        learning_rate : float
            Base learning rate for non-adaptive ablation schedules. The
            ``adaptive`` BOA schedule calibrates a separate rate per expert.
        use_gradient : bool
            Whether to use gradient-based updates
        lr_schedule : str
            Learning rate schedule. ``adaptive`` reproduces the per-expert
            Bernstein update in ``opera::BOA``; the other choices retain a
            fixed/scheduled exponential-weighting mode for ablations.
            - 'constant': eta_t = eta (best for regime-switching)
            - 'sqrt': eta_t = eta / sqrt(t) (original BOA, too aggressive)
            - 'log': eta_t = eta / log(t + 2) (moderate decay)
            - 'poly025': eta_t = eta / (t^0.25) (slow decay)
            - 'poly06': eta_t = eta / (t^0.6) (faster than poly025)
        verbose : bool
            Enable detailed tracing output
        """
        self.n_experts = n_experts
        self.eta = learning_rate
        self.use_gradient = use_gradient
        self.lr_schedule = lr_schedule
        self.verbose = verbose

        # Initialize uniform weights
        self.prior = np.ones(n_experts) / n_experts
        self.weights = self.prior.copy()

        # Cumulative quantities for BOA
        self.cumulative_losses = np.zeros(n_experts)
        self.cumulative_gradient_losses = np.zeros(n_experts)
        self.regularized_regret = np.zeros(n_experts)
        self.variance = np.zeros(n_experts)
        self.regret_bound = np.full(n_experts, 2.0 ** -20)
        self.adaptive_eta = np.ones(n_experts)
        self.t = 0

        if self.verbose:
            print(f"\n[BOA INIT] Initialized BOA aggregator")
            print(f"[BOA INIT]   - n_experts: {n_experts}")
            print(f"[BOA INIT]   - learning_rate (eta): {learning_rate}")
            print(f"[BOA INIT]   - lr_schedule: {lr_schedule}")
            print(f"[BOA INIT]   - use_gradient: {use_gradient}")
            print(f"[BOA INIT]   - initial weights: {self.weights}")

    def _compute_learning_rate(self, t: int) -> float:
        """Compute learning rate based on schedule."""
        if self.lr_schedule == 'constant':
            return self.eta
        elif self.lr_schedule == 'sqrt':
            return self.eta / np.sqrt(t)
        elif self.lr_schedule == 'log':
            return self.eta / np.log(t + 1)  # t+1 to avoid log(1)=0 at t=1
        elif self.lr_schedule == 'poly025':
            return self.eta / (t ** 0.25)
        elif self.lr_schedule == 'poly06':
            return self.eta / (t ** 0.6)
        else:
            # Default to constant for unknown schedules
            print(f"Warning: Unknown lr_schedule '{self.lr_schedule}', using 'constant'")
            return self.eta

    def update(self, y_true: float, expert_predictions: np.ndarray, tau: float):
        """
        Update weights based on observed outcome and expert predictions.

        Parameters
        ----------
        y_true : float
            True observed value
        expert_predictions : np.ndarray, shape (n_experts,)
            Predictions from each expert
        tau : float
            Quantile level for pinball loss
        """
        self.t += 1

        # Compute losses for each expert
        losses = np.array([pinball_loss(y_true, pred, tau) for pred in expert_predictions])

        # Update cumulative losses
        self.cumulative_losses += losses

        if self.lr_schedule == 'adaptive':
            aggregate_prediction = self.predict(expert_predictions)
            if self.use_gradient:
                gradient = float(pinball_loss_gradient(y_true, aggregate_prediction, tau))
                regrets = gradient * (aggregate_prediction - expert_predictions)
            else:
                aggregate_loss = float(pinball_loss(y_true, aggregate_prediction, tau))
                regrets = aggregate_loss - losses

            self.regret_bound = np.maximum(self.regret_bound, np.abs(regrets))
            dyadic_bound = 2.0 ** np.ceil(np.log2(self.regret_bound))
            self.variance += regrets ** 2
            variance_eta = np.full(self.n_experts, np.inf)
            positive_variance = self.variance > 0
            variance_eta[positive_variance] = np.sqrt(
                np.log(1.0 / self.prior[positive_variance])
                / self.variance[positive_variance]
            )
            self.adaptive_eta = np.minimum(1.0 / dyadic_bound, variance_eta)

            regularized_increment = 0.5 * (
                regrets
                - self.adaptive_eta * regrets ** 2
                + dyadic_bound * (self.adaptive_eta * regrets > 0.5)
            )
            self.regularized_regret += regularized_increment
            log_weights = (
                np.log(self.adaptive_eta)
                + np.log(self.prior)
                + self.adaptive_eta * self.regularized_regret
            )
            log_weights -= np.max(log_weights)
            self.weights = np.exp(log_weights)
            self.weights /= np.sum(self.weights)
            return

        # Detailed trace for select time steps
        show_detail = self.verbose and (self.t <= 5 or self.t % 50 == 0)

        if show_detail:
            print(f"\n[BOA UPDATE] t={self.t}")
            print(f"[BOA UPDATE]   y_true: {y_true:.4f}, tau: {tau:.4f}")
            print(f"[BOA UPDATE]   expert_predictions: {expert_predictions}")
            print(f"[BOA UPDATE]   pinball_losses: {losses}")
            print(f"[BOA UPDATE]   cumulative_losses: {self.cumulative_losses}")

        if self.use_gradient:
            # Gradient trick: linearize the pinball loss at the aggregate
            # prediction.  Evaluating a separate gradient at each expert is
            # incorrect for pinball loss: all experts on the same side of y
            # receive the same gradient and therefore cannot be distinguished.
            aggregate_prediction = self.predict(expert_predictions)
            gradient = float(pinball_loss_gradient(y_true, aggregate_prediction, tau))
            gradient_losses = gradient * (expert_predictions - aggregate_prediction)
            self.cumulative_gradient_losses += gradient_losses

            # Compute learning rate using schedule
            eta_t = self._compute_learning_rate(self.t)

            # Update log-weights
            log_weights = -eta_t * self.cumulative_gradient_losses

            # Normalize to get probabilities
            log_weights = log_weights - np.max(log_weights)  # numerical stability
            self.weights = np.exp(log_weights)
            self.weights = self.weights / np.sum(self.weights)

            if show_detail:
                print(f"[BOA UPDATE]   aggregate gradient: {gradient}")
                print(f"[BOA UPDATE]   linearized losses: {gradient_losses}")
                print(f"[BOA UPDATE]   eta_t ({self.lr_schedule}): {eta_t:.6f}")
                print(f"[BOA UPDATE]   log_weights (before norm): {-eta_t * self.cumulative_gradient_losses}")
                print(f"[BOA UPDATE]   updated weights: {self.weights}")
        else:
            # Standard exponential weighting
            eta_t = self._compute_learning_rate(self.t)
            log_weights = -eta_t * self.cumulative_losses
            log_weights = log_weights - np.max(log_weights)
            self.weights = np.exp(log_weights)
            self.weights = self.weights / np.sum(self.weights)

            if show_detail:
                print(f"[BOA UPDATE]   eta_t ({self.lr_schedule}): {eta_t:.6f}")
                print(f"[BOA UPDATE]   log_weights (before norm): {-eta_t * self.cumulative_losses}")
                print(f"[BOA UPDATE]   updated weights: {self.weights}")

    def predict(self, expert_predictions: np.ndarray) -> float:
        """
        Aggregate expert predictions using current weights.

        Parameters
        ----------
        expert_predictions : np.ndarray, shape (n_experts,)
            Predictions from each expert

        Returns
        -------
        prediction : float
            Weighted combination of expert predictions
        """
        return np.dot(self.weights, expert_predictions)

    def get_weights(self) -> np.ndarray:
        """Get current weights."""
        return self.weights.copy()


def fit_predict_AgACI(
    y_lowers_experts: np.ndarray,
    y_uppers_experts: np.ndarray,
    y_true: np.ndarray,
    alpha: float = 0.1,
    learning_rate: float = 0.5,
    use_gradient: bool = True,
    lr_schedule: str = 'adaptive',
    verbose: bool = False
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Aggregate multiple ACI experts using BOA.

    Parameters
    ----------
    y_lowers_experts : np.ndarray, shape (n_experts, T)
        Lower bounds from each ACI expert (different gammas)
    y_uppers_experts : np.ndarray, shape (n_experts, T)
        Upper bounds from each ACI expert
    y_true : np.ndarray, shape (T,)
        True observed values
    alpha : float
        Miscoverage rate (e.g., 0.1 for 90% coverage)
    learning_rate : float
        Learning rate for BOA
    use_gradient : bool
        Whether to use gradient-based updates
    lr_schedule : str
        Learning rate schedule: 'constant', 'sqrt', 'log', 'poly025', 'poly06'
    verbose : bool
        Enable detailed tracing output

    Returns
    -------
    y_lower_agg : np.ndarray, shape (T,)
        Aggregated lower bounds
    y_upper_agg : np.ndarray, shape (T,)
        Aggregated upper bounds
    weights_lower : np.ndarray, shape (T, n_experts)
        Weight history for lower bounds
    weights_upper : np.ndarray, shape (T, n_experts)
        Weight history for upper bounds
    """
    n_experts, T = y_lowers_experts.shape

    if verbose:
        print(f"\n[FIT_PREDICT_AGACI] Starting AgACI aggregation")
        print(f"[FIT_PREDICT_AGACI] n_experts: {n_experts}, T: {T}")
        print(f"[FIT_PREDICT_AGACI] alpha: {alpha}")
        print(f"[FIT_PREDICT_AGACI] lr_schedule: {lr_schedule}")
        print(f"[FIT_PREDICT_AGACI] Quantile levels: tau_lower={alpha/2:.4f}, tau_upper={1-alpha/2:.4f}")

    # Initialize BOA aggregators for lower and upper bounds separately
    if verbose:
        print(f"\n[FIT_PREDICT_AGACI] Initializing BOA for lower bounds...")
    boa_lower = BOA(n_experts, learning_rate, use_gradient, lr_schedule, verbose=verbose)
    if verbose:
        print(f"\n[FIT_PREDICT_AGACI] Initializing BOA for upper bounds...")
    boa_upper = BOA(n_experts, learning_rate, use_gradient, lr_schedule, verbose=verbose)

    # Quantile levels
    tau_lower = alpha / 2
    tau_upper = 1 - alpha / 2

    # Storage
    y_lower_agg = np.zeros(T)
    y_upper_agg = np.zeros(T)
    weights_lower_history = np.zeros((T, n_experts))
    weights_upper_history = np.zeros((T, n_experts))

    if verbose:
        print(f"\n[FIT_PREDICT_AGACI] Starting online aggregation loop...")

    for t in range(T):
        # Get predictions from all experts
        lower_preds = y_lowers_experts[:, t]
        upper_preds = y_uppers_experts[:, t]

        # Get aggregated predictions
        y_lower_agg[t] = boa_lower.predict(lower_preds)
        y_upper_agg[t] = boa_upper.predict(upper_preds)

        # Store weights (BEFORE update, as these are the weights used for prediction)
        weights_lower_history[t] = boa_lower.get_weights()
        weights_upper_history[t] = boa_upper.get_weights()

        # Show aggregation details for select time steps
        if verbose and (t < 5 or t % 50 == 0):
            print(f"\n[AGGREGATION] t={t}")
            print(f"[AGGREGATION]   y_true: {y_true[t]:.4f}")
            print(f"[AGGREGATION]   lower_preds (experts): {lower_preds}")
            print(f"[AGGREGATION]   upper_preds (experts): {upper_preds}")
            print(f"[AGGREGATION]   weights_lower: {weights_lower_history[t]}")
            print(f"[AGGREGATION]   y_lower_agg: {y_lower_agg[t]:.4f}")
            print(f"[AGGREGATION]   y_upper_agg: {y_upper_agg[t]:.4f}")
            print(f"[AGGREGATION]   interval_length: {y_upper_agg[t] - y_lower_agg[t]:.4f}")
            covered = (y_true[t] >= y_lower_agg[t]) and (y_true[t] <= y_upper_agg[t])
            print(f"[AGGREGATION]   covered: {covered}")

        # Update weights based on observed outcome
        if verbose and (t < 5 or t % 50 == 0):
            print(f"\n[AGGREGATION] Updating weights for lower bound...")
        boa_lower.update(y_true[t], lower_preds, tau_lower)

        if verbose and (t < 5 or t % 50 == 0):
            print(f"\n[AGGREGATION] Updating weights for upper bound...")
        boa_upper.update(y_true[t], upper_preds, tau_upper)

    if verbose:
        print(f"\n[FIT_PREDICT_AGACI] Aggregation complete!")
        print(f"[FIT_PREDICT_AGACI] Final weights_lower: {boa_lower.get_weights()}")
        print(f"[FIT_PREDICT_AGACI] Final weights_upper: {boa_upper.get_weights()}")

    return y_lower_agg, y_upper_agg, weights_lower_history, weights_upper_history


def run_agaci(
    y_lowers_aci: np.ndarray,
    y_uppers_aci: np.ndarray,
    y_true: np.ndarray,
    alpha: float = 0.1,
    eta: float = 0.1,
    use_gradient: bool = True,
    lr_schedule: str = 'adaptive',
    verbose: bool = False,
    coverage_loss: bool = False,
    width_penalty: float = 0.1,
) -> dict:
    """
    Wrapper function to run AgACI and return all relevant information.

    Parameters
    ----------
    y_lowers_aci : np.ndarray, shape (n_gammas, test_size)
        Lower bounds from ACI with different gamma values
    y_uppers_aci : np.ndarray, shape (n_gammas, test_size)
        Upper bounds from ACI with different gamma values
    y_true : np.ndarray, shape (test_size,)
        True values for the test period
    alpha : float
        Miscoverage rate
    eta : float
        Learning rate for BOA
    use_gradient : bool
        Use gradient-based BOA updates (ignored when coverage_loss=True)
    lr_schedule : str
        Learning rate schedule: 'constant', 'sqrt', 'log', 'poly025', 'poly06'
    verbose : bool
        Enable detailed tracing output
    coverage_loss : bool
        When True, use interval-score loss (miscoverage + width) with shared
        weights instead of independent pinball-loss BOA for lower/upper.
        This prevents the upper-bound BOA from collapsing onto narrow experts.
    width_penalty : float
        Weight on normalised interval width in the coverage loss.
        Only used when coverage_loss=True.

    Returns
    -------
    results : dict
        Dictionary containing:
        - 'lower': Aggregated lower bounds
        - 'upper': Aggregated upper bounds
        - 'weights_lower': Weight history for lower bounds
        - 'weights_upper': Weight history for upper bounds
        - 'coverage': Empirical coverage
        - 'median_length': Median interval length
    """
    if verbose:
        print(f"\n[AGACI_INTERVALS] Wrapper function called")
        print(f"[AGACI_INTERVALS] Input shapes:")
        print(f"[AGACI_INTERVALS]   y_lowers_aci: {y_lowers_aci.shape}")
        print(f"[AGACI_INTERVALS]   y_uppers_aci: {y_uppers_aci.shape}")
        print(f"[AGACI_INTERVALS]   y_true: {y_true.shape}")
        print(f"[AGACI_INTERVALS]   coverage_loss: {coverage_loss}, width_penalty: {width_penalty}")

    if coverage_loss:
        lower_agg, upper_agg, weights_history = _run_agaci_coverage(
            y_lowers_aci, y_uppers_aci, y_true, alpha, eta, lr_schedule,
            width_penalty, verbose
        )
        weights_lower = weights_history
        weights_upper = weights_history  # shared weights
    else:
        lower_agg, upper_agg, weights_lower, weights_upper = fit_predict_AgACI(
            y_lowers_aci, y_uppers_aci, y_true, alpha, eta, use_gradient,
            lr_schedule, verbose=verbose
        )

    # Compute metrics
    covered = (y_true >= lower_agg) & (y_true <= upper_agg)
    coverage = np.mean(covered)
    lengths = upper_agg - lower_agg
    median_length = np.median(lengths)

    if verbose:
        print(f"\n[AGACI_INTERVALS] Computing final metrics...")
        print(f"[AGACI_INTERVALS]   Coverage: {coverage:.4f}")
        print(f"[AGACI_INTERVALS]   Median length: {median_length:.4f}")
        print(f"[AGACI_INTERVALS]   Mean length: {np.mean(lengths):.4f}")

    return {
        'lower': lower_agg,
        'upper': upper_agg,
        'weights_lower': weights_lower,
        'weights_upper': weights_upper,
        'coverage': coverage,
        'median_length': median_length,
        'lengths': lengths,
        'covered': covered
    }


def _run_agaci_coverage(
    y_lowers: np.ndarray,
    y_uppers: np.ndarray,
    y_true: np.ndarray,
    alpha: float,
    eta: float,
    lr_schedule: str,
    width_penalty: float,
    verbose: bool,
):
    """
    Coverage-aware online aggregation using the Interval Score
    (Gneiting & Raftery, 2007).

    Loss per expert k at time t:
        IS_k(t) = (u_k - l_k)
                  + (2/alpha) * max(l_k - y_t, 0)
                  + (2/alpha) * max(y_t - u_k, 0)

    The Interval Score is a proper scoring rule that:
      - Rewards tighter intervals (width term)
      - Penalises miscoverage proportionally to the distance the true value
        falls outside the interval (unlike 0/1 loss)
    Losses are normalised by the global max width to keep the learning rate
    scale-independent.
    """
    n_experts, T = y_lowers.shape
    weights = np.ones(n_experts) / n_experts

    # Global max width for normalisation (avoids per-step scale changes)
    max_width = np.max(y_uppers - y_lowers)
    if max_width == 0:
        max_width = 1.0

    y_lower_agg = np.zeros(T)
    y_upper_agg = np.zeros(T)
    weights_history = np.zeros((T, n_experts))

    t = 0
    for step in range(T):
        # Predict
        y_lower_agg[step] = np.dot(weights, y_lowers[:, step])
        y_upper_agg[step] = np.dot(weights, y_uppers[:, step])
        weights_history[step] = weights

        # Learning-rate schedule
        t += 1
        if lr_schedule == 'constant':
            eta_t = eta
        elif lr_schedule == 'sqrt':
            eta_t = eta / np.sqrt(t)
        elif lr_schedule == 'log':
            eta_t = eta / np.log(t + 1)
        else:
            eta_t = eta

        # Per-expert Interval Score (Gneiting & Raftery, 2007)
        # IS = (u-l) + (2/alpha)*max(l-y, 0) + (2/alpha)*max(y-u, 0)
        # Always differentiates experts: width term is always present,
        # miscoverage penalty is proportional to distance (not 0/1).
        yt = y_true[step]
        losses = np.empty(n_experts)
        for k in range(n_experts):
            l_k, u_k = y_lowers[k, step], y_uppers[k, step]
            width_norm = (u_k - l_k) / max_width
            # Distance-based miscoverage
            if yt < l_k:
                miss_norm = (l_k - yt) / max_width
            elif yt > u_k:
                miss_norm = (yt - u_k) / max_width
            else:
                miss_norm = 0.0
            losses[k] = width_penalty * width_norm + (2.0 / alpha) * miss_norm

        # Multiplicative-weights update
        log_w = np.log(weights) - eta_t * losses
        log_w -= np.max(log_w)  # numerical stability
        weights = np.exp(log_w)
        weights /= np.sum(weights)

        if verbose and (step < 3 or step % 100 == 0):
            print(f"[COV-BOA] t={step}  y={yt:.3f}  "
                  f"agg=[{y_lower_agg[step]:.3f}, {y_upper_agg[step]:.3f}]  "
                  f"losses={losses}  weights={weights}")

    return y_lower_agg, y_upper_agg, weights_history
