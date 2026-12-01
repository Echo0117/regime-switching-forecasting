"""Conformal changepoint-localization primitives (MCP) and synthetic generators.

Reduced, self-contained module. It provides:

1. The synthetic single-change generators used by the Task 2B coverage study
   (Gaussian mean shift, Gaussian variance shift, AR(1) mean shift).
2. A "full MCP" offline changepoint-localization procedure: for every candidate
   boundary it forms per-segment conformal rank p-values, tests them for
   uniformity with a Kolmogorov-Smirnov statistic, and inverts the test to
   obtain a confidence set.  This follows the matrix-of-conformal-p-values
   construction of Dandapanthula and Ramdas (2026); it is a simplified
   implementation, not a complete reproduction of every optimization or
   theorem condition in that paper.

All internal time indices are zero-based. A changepoint ``tau`` means
``y[:tau]`` is pre-change and ``y[tau:]`` is post-change.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Callable

import numpy as np
from scipy import stats


def _validate_tau(n: int, tau: int) -> None:
    if n < 2:
        raise ValueError("n must be at least 2.")
    if tau <= 0 or tau >= n:
        raise ValueError("tau must satisfy 0 < tau < n.")


def generate_gaussian_mean_shift(
    n: int,
    tau: int,
    mu0: float = -1.0,
    mu1: float = 1.0,
    sigma: float = 1.0,
    seed: int | None = None,
) -> dict[str, Any]:
    """Generate independent Gaussian observations with a mean shift at tau."""
    _validate_tau(n, tau)
    if sigma <= 0:
        raise ValueError("sigma must be positive.")

    rng = np.random.default_rng(seed)
    y = np.empty(n, dtype=float)
    y[:tau] = rng.normal(mu0, sigma, size=tau)
    y[tau:] = rng.normal(mu1, sigma, size=n - tau)
    labels = np.zeros(n, dtype=int)
    labels[tau:] = 1
    return {
        "y": y,
        "true_tau": tau,
        "regime_labels": labels,
        "metadata": {
            "data_type": "gaussian_mean_shift",
            "n": n,
            "tau": tau,
            "mu0": mu0,
            "mu1": mu1,
            "sigma": sigma,
            "seed": seed,
        },
    }


def generate_gaussian_variance_shift(
    n: int,
    tau: int,
    mu: float = 0.0,
    sigma0: float = 1.0,
    sigma1: float = 2.0,
    seed: int | None = None,
) -> dict[str, Any]:
    """Generate independent Gaussian observations with a variance shift."""
    _validate_tau(n, tau)
    if sigma0 <= 0 or sigma1 <= 0:
        raise ValueError("sigma0 and sigma1 must be positive.")

    rng = np.random.default_rng(seed)
    y = np.empty(n, dtype=float)
    y[:tau] = rng.normal(mu, sigma0, size=tau)
    y[tau:] = rng.normal(mu, sigma1, size=n - tau)
    labels = np.zeros(n, dtype=int)
    labels[tau:] = 1
    return {
        "y": y,
        "true_tau": tau,
        "regime_labels": labels,
        "metadata": {
            "data_type": "gaussian_variance_shift",
            "n": n,
            "tau": tau,
            "mu": mu,
            "sigma0": sigma0,
            "sigma1": sigma1,
            "seed": seed,
        },
    }


def generate_ar1_mean_shift(
    n: int,
    tau: int,
    mu0: float = 0.0,
    mu1: float = 2.0,
    phi: float = 0.5,
    sigma: float = 1.0,
    seed: int | None = None,
) -> dict[str, Any]:
    """Generate an AR(1) series whose stationary mean changes at tau."""
    _validate_tau(n, tau)
    if sigma <= 0:
        raise ValueError("sigma must be positive.")
    if abs(phi) >= 1:
        raise ValueError("This demo expects abs(phi) < 1.")

    rng = np.random.default_rng(seed)
    y = np.empty(n, dtype=float)
    y[0] = rng.normal(mu0, sigma / math.sqrt(1.0 - phi**2))
    for i in range(1, n):
        mu = mu0 if i < tau else mu1
        y[i] = mu + phi * (y[i - 1] - mu) + rng.normal(0.0, sigma)

    labels = np.zeros(n, dtype=int)
    labels[tau:] = 1
    return {
        "y": y,
        "true_tau": tau,
        "regime_labels": labels,
        "metadata": {
            "data_type": "ar1_mean_shift",
            "n": n,
            "tau": tau,
            "mu0": mu0,
            "mu1": mu1,
            "phi": phi,
            "sigma": sigma,
            "seed": seed,
        },
    }


def randomized_rank_pvalue(
    row: np.ndarray,
    target_position: int,
    rng: np.random.Generator,
    tie_method: str = "randomized",
) -> float:
    """
    Compute conformal rank p-value for row[target_position].

    Notebook convention:
        p = (# values < target + U * # values == target) / len(row)

    tie_method:
        "randomized": use U ~ Uniform(0,1)
        "midrank": use 0.5 for ties
        "conservative": use all ties

    The notebook sometimes reports one-based changepoint labels. This script
    keeps zero-based indices throughout.
    """
    values = np.asarray(row, dtype=float).reshape(-1)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return math.nan

    target = np.asarray(row, dtype=float).reshape(-1)[target_position]
    if not np.isfinite(target):
        return math.nan

    n_less = np.sum(values < target)
    n_equal = np.sum(values == target)
    if tie_method == "randomized":
        tie_weight = float(rng.uniform())
    elif tie_method == "midrank":
        tie_weight = 0.5
    elif tie_method == "conservative":
        tie_weight = 1.0
    else:
        raise ValueError(f"Unsupported tie_method: {tie_method}")

    p_value = (n_less + tie_weight * n_equal) / float(len(values))
    return float(np.clip(p_value, np.finfo(float).tiny, 1.0))


def _ks_1samp_uniform(pvals: np.ndarray, ks_exact_cutoff: int = 300) -> float:
    clean = np.asarray(pvals, dtype=float)
    clean = clean[np.isfinite(clean)]
    if len(clean) < 2:
        return 1.0
    method = "exact" if len(clean) <= ks_exact_cutoff else "asymp"
    try:
        return float(stats.ks_1samp(clean, stats.uniform.cdf, method=method).pvalue)
    except Exception:
        return 1.0


def compute_changepoint_pvalue_full_mcp(
    n: int,
    t: int,
    left_row: Callable[[int], np.ndarray | None],
    right_row: Callable[[int], np.ndarray | None],
    rng: np.random.Generator,
    tie_method: str = "randomized",
    ks_exact_cutoff: int = 300,
) -> dict[str, Any]:
    """
    Compute the MCP candidate p-value for H0_t: changepoint = t.

    For candidate t:
      left side rows:
        r = 0,...,t
        row = left_row(r)
        target = row[-1]
      right side rows:
        r = t+1,...,n-1
        row = right_row(r)
        target = row[0]

    All candidate and row indices are zero-based.
    """
    left_pvals: list[float] = []
    right_pvals: list[float] = []

    for r in range(0, t + 1):
        row = left_row(r)
        if row is not None:
            p_val = randomized_rank_pvalue(row, -1, rng, tie_method)
            if np.isfinite(p_val):
                left_pvals.append(p_val)

    for r in range(t + 1, n):
        row = right_row(r)
        if row is not None:
            p_val = randomized_rank_pvalue(row, 0, rng, tie_method)
            if np.isfinite(p_val):
                right_pvals.append(p_val)

    left_array = np.asarray(left_pvals, dtype=float)
    right_array = np.asarray(right_pvals, dtype=float)
    p_left = _ks_1samp_uniform(left_array, ks_exact_cutoff)
    p_right = _ks_1samp_uniform(right_array, ks_exact_cutoff)
    p_min = min(p_left, p_right)
    p_combined = 1.0 - (1.0 - p_min) ** 2

    return {
        "p_value": float(np.clip(p_combined, 0.0, 1.0)),
        "p_left": p_left,
        "p_right": p_right,
        "left_conformal_pvalues": left_array,
        "right_conformal_pvalues": right_array,
        "n_left": len(left_array),
        "n_right": len(right_array),
    }


def full_mcp_pvalues_from_row_functions(
    n: int,
    left_row_fn: Callable[[int, int], np.ndarray | None],
    right_row_fn: Callable[[int, int], np.ndarray | None],
    alpha: float = 0.05,
    tie_method: str = "randomized",
    seed: int | None = None,
    n_jobs: int = 1,
    verbose: int = 0,
) -> dict[str, Any]:
    """
    Compute notebook-style MCP candidate p-values.

    left_row_fn(t, r) gives the left row for candidate t and row index r.
    right_row_fn(t, r) gives the right row for candidate t and row index r.

    Internally, t=0,...,n-2 denotes a split after index t, with left side
    0,...,t and right side t+1,...,n-1. Public output uses this script's
    changepoint convention tau=t+1, so candidates are 1,...,n-1 and
    p_values[k] corresponds to public candidate tau=k+1.
    """
    if n < 2:
        raise ValueError("n must be at least 2.")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1).")

    base_seed = 0 if seed is None else int(seed)
    internal_candidates = np.arange(n - 1, dtype=int)
    candidates = internal_candidates + 1

    def evaluate_candidate(t: int) -> dict[str, Any]:
        rng = np.random.default_rng(base_seed + int(t) + 1)
        left_row = lambda r: left_row_fn(t, r)
        right_row = lambda r: right_row_fn(t, r)
        out = compute_changepoint_pvalue_full_mcp(
            n=n,
            t=t,
            left_row=left_row,
            right_row=right_row,
            rng=rng,
            tie_method=tie_method,
        )
        out["candidate"] = int(t)
        return out

    use_parallel = n_jobs != 1
    if use_parallel:
        try:
            from joblib import Parallel, delayed

            results = Parallel(n_jobs=n_jobs, verbose=verbose)(
                delayed(evaluate_candidate)(int(t)) for t in internal_candidates
            )
        except Exception as exc:
            warnings.warn(f"joblib unavailable or failed; falling back to serial: {exc}")
            results = [evaluate_candidate(int(t)) for t in internal_candidates]
    else:
        results = [evaluate_candidate(int(t)) for t in internal_candidates]

    p_values = np.array([res["p_value"] for res in results], dtype=float)
    p_left_values = np.array([res["p_left"] for res in results], dtype=float)
    p_right_values = np.array([res["p_right"] for res in results], dtype=float)
    confidence_set = candidates[p_values >= alpha]
    tau_hat = int(candidates[int(np.nanargmax(p_values))])

    if len(confidence_set) == 0:
        ci_left = None
        ci_right = None
    else:
        ci_left = int(np.min(confidence_set))
        ci_right = int(np.max(confidence_set))

    return {
        "p_values": p_values,
        "p_left_values": p_left_values,
        "p_right_values": p_right_values,
        "candidates": candidates,
        "internal_candidates": internal_candidates,
        "confidence_set": confidence_set,
        "ci_left": ci_left,
        "ci_right": ci_right,
        "tau_hat": tau_hat,
        "alpha": alpha,
        "tie_method": tie_method,
    }


def make_oracle_gaussian_row_functions(
    y: np.ndarray,
    mu0: float = -1.0,
    mu1: float = 1.0,
    sigma0: float = 1.0,
    sigma1: float = 1.0,
    eps: float = 1e-12,
) -> tuple[Callable[[int, int], np.ndarray | None], Callable[[int, int], np.ndarray | None]]:
    """
    Oracle likelihood-ratio score.

    left_scores = f1(y) / f0(y)
    right_scores = f0(y) / f1(y)

    left_row_fn(t, r): return left_scores[:r+1]
    right_row_fn(t, r): return right_scores[r:]
    """
    values = np.asarray(y, dtype=float).reshape(-1)
    f0 = np.maximum(stats.norm.pdf(values, loc=mu0, scale=sigma0), eps)
    f1 = np.maximum(stats.norm.pdf(values, loc=mu1, scale=sigma1), eps)
    left_scores = f1 / f0
    right_scores = f0 / f1

    def left_row_fn(t: int, r: int) -> np.ndarray | None:
        return left_scores[: r + 1]

    def right_row_fn(t: int, r: int) -> np.ndarray | None:
        return right_scores[r:]

    return left_row_fn, right_row_fn


def _prefix_means(values: np.ndarray) -> np.ndarray:
    counts = np.arange(1, len(values) + 1, dtype=float)
    return np.cumsum(values) / counts


def _suffix_means(values: np.ndarray) -> np.ndarray:
    rev_counts = np.arange(1, len(values) + 1, dtype=float)
    return (np.cumsum(values[::-1]) / rev_counts)[::-1]


def make_parametric_gaussian_row_functions(
    y: np.ndarray,
    eps: float = 1e-12,
) -> tuple[Callable[[int, int], np.ndarray | None], Callable[[int, int], np.ndarray | None]]:
    """
    Parametric learned Gaussian mean-shift score from the notebook.

    Estimate prefix means and suffix means.

    left_row_fn(t, r):
      use suffix mean from t+1:n as alternative mean mu1_suffix
      use prefix mean from 0:r as baseline mean mu0_r
      return exp(-0.5*(vals-mu1_suffix)^2) / exp(-0.5*(vals-mu0_r)^2)

    right_row_fn(t, r):
      use prefix mean from 0:t as baseline mean mu0_t
      use suffix mean from r:n as alternative mean mu1_r
      return exp(-0.5*(vals-mu0_t)^2) / exp(-0.5*(vals-mu1_r)^2)
    """
    values = np.asarray(y, dtype=float).reshape(-1)
    n = len(values)
    prefix_mean = _prefix_means(values)
    suffix_mean = _suffix_means(values)

    def density_ratio(vals: np.ndarray, numerator_mu: float, denominator_mu: float) -> np.ndarray:
        log_ratio = -0.5 * (vals - numerator_mu) ** 2 + 0.5 * (vals - denominator_mu) ** 2
        return np.exp(np.clip(log_ratio, -700.0, 700.0)) + eps

    def left_row_fn(t: int, r: int) -> np.ndarray | None:
        if t + 1 >= n:
            return np.array([1.0], dtype=float)
        vals = values[: r + 1]
        return density_ratio(vals, suffix_mean[t + 1], prefix_mean[r])

    def right_row_fn(t: int, r: int) -> np.ndarray | None:
        vals = values[r:]
        return density_ratio(vals, prefix_mean[t], suffix_mean[r])

    return left_row_fn, right_row_fn


def compute_kde_safe(data: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    """
    Return a callable density estimator.

    If len(data) <= 1 or gaussian_kde fails, return a small Gaussian fallback
    density. Else return scipy.stats.gaussian_kde(data, bw_method="scott").
    """
    values = np.asarray(data, dtype=float).reshape(-1)
    values = values[np.isfinite(values)]
    if len(values) > 1:
        try:
            kde = stats.gaussian_kde(values, bw_method="scott")
            return lambda x: np.asarray(kde(np.asarray(x, dtype=float)), dtype=float)
        except Exception:
            pass

    center = float(np.mean(values)) if len(values) else 0.0
    scale = float(np.std(values)) if len(values) > 1 else 1.0
    scale = max(scale, 1e-3)
    return lambda x: stats.norm.pdf(np.asarray(x, dtype=float), loc=center, scale=scale)


def make_kde_row_functions(
    y: np.ndarray,
    eps: float = 1e-12,
) -> tuple[Callable[[int, int], np.ndarray | None], Callable[[int, int], np.ndarray | None]]:
    """
    KDE learned score from the notebook.

    Precompute prefix KDEs and suffix KDEs.

    left_row_fn(t, r):
      numerator: suffix_kde[t+1](x[:r+1])
      denominator: prefix_kde[r](x[:r+1])

    right_row_fn(t, r):
      numerator: prefix_kde[t](x[r:])
      denominator: suffix_kde[r](x[r:])

    This is O(n^2) KDE-heavy and should only be used for small n, e.g. n <= 300.
    """
    values = np.asarray(y, dtype=float).reshape(-1)
    n = len(values)
    prefix_kdes = [compute_kde_safe(values[: i + 1]) for i in range(n)]
    suffix_kdes = [compute_kde_safe(values[i:]) for i in range(n)]

    def left_row_fn(t: int, r: int) -> np.ndarray | None:
        if t + 1 >= n:
            return np.array([1.0], dtype=float)
        vals = values[: r + 1]
        numerator = np.maximum(suffix_kdes[t + 1](vals), eps)
        denominator = np.maximum(prefix_kdes[r](vals), eps)
        return numerator / denominator

    def right_row_fn(t: int, r: int) -> np.ndarray | None:
        vals = values[r:]
        numerator = np.maximum(prefix_kdes[t](vals), eps)
        denominator = np.maximum(suffix_kdes[r](vals), eps)
        return numerator / denominator

    return left_row_fn, right_row_fn


def run_full_mcp_offline(
    y: np.ndarray,
    alpha: float = 0.05,
    score_method: str = "oracle",
    mu0: float = -1.0,
    mu1: float = 1.0,
    sigma0: float = 1.0,
    sigma1: float = 1.0,
    tie_method: str = "randomized",
    seed: int | None = None,
    n_jobs: int = 1,
    kde_warn_n: int = 300,
) -> dict[str, Any]:
    """
    Run notebook-faithful full MCP on 1D data.

    score_method:
      "oracle"
      "parametric"
      "kde"
    """
    values = np.asarray(y, dtype=float).reshape(-1)
    if score_method == "oracle":
        left_fn, right_fn = make_oracle_gaussian_row_functions(
            values, mu0=mu0, mu1=mu1, sigma0=sigma0, sigma1=sigma1
        )
    elif score_method == "parametric":
        left_fn, right_fn = make_parametric_gaussian_row_functions(values)
    elif score_method == "kde":
        if len(values) > kde_warn_n:
            warnings.warn(f"KDE full MCP can be slow for n > {kde_warn_n}.")
        left_fn, right_fn = make_kde_row_functions(values)
    else:
        raise ValueError(f"Unsupported score_method: {score_method}")

    result = full_mcp_pvalues_from_row_functions(
        n=len(values),
        left_row_fn=left_fn,
        right_row_fn=right_fn,
        alpha=alpha,
        tie_method=tie_method,
        seed=seed,
        n_jobs=n_jobs,
    )
    result.update(
        {
            "score_method": score_method,
            "n": len(values),
            "mu0": mu0,
            "mu1": mu1,
            "sigma0": sigma0,
            "sigma1": sigma1,
        }
    )
    return result
