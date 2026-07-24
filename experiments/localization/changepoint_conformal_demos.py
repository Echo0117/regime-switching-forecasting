"""Standalone educational changepoint conformal inference demos.

This file is self-contained and does not import from, modify, or depend on any
existing project code. It implements two simplified research demos:

1. An MCP-style offline changepoint localization procedure based on conformal
   rank p-values and test inversion.
2. A post-detection sequential changepoint localization procedure inspired by
   Saha and Ramdas, specialized here to a known-Gaussian mean-shift setting.

The offline section includes both a fast educational approximation and a more
notebook-faithful MCP implementation with candidate-specific row functions,
per-candidate conformal p-values, and KS uniformity tests.

All internal time indices are zero-based. A changepoint ``tau`` means
``y[:tau]`` is pre-change and ``y[tau:]`` is post-change.

These implementations are intended for explanation and experimentation. They
are not complete reproductions of all algorithms, optimizations, or theorem
conditions in the published papers.

When run as a script, outputs are written only under
``output/localization/`` by default.
"""

from __future__ import annotations

import argparse
import math
import warnings
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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


def _rolling_bounds(i: int, n: int, window: int) -> tuple[int, int]:
    half = max(1, window) // 2
    lo = max(0, i - half)
    hi = min(n, i + half + 1)
    return lo, hi


def make_score_series(
    y: np.ndarray,
    score_type: str = "identity",
    y_pred: np.ndarray | None = None,
    y_std: np.ndarray | None = None,
    window: int = 15,
) -> np.ndarray:
    """Construct a one-dimensional score series for changepoint localization."""
    values = np.asarray(y, dtype=float).reshape(-1)
    n = len(values)
    if n == 0:
        return values.copy()

    finite_median = np.nanmedian(values)
    filled = np.where(np.isfinite(values), values, finite_median)

    if score_type == "identity":
        scores = filled.copy()
    elif score_type == "abs_centered":
        center = np.nanmedian(values)
        scores = np.abs(filled - center)
    elif score_type == "local_mean":
        scores = np.array(
            [
                np.nanmean(filled[s:e])
                for s, e in (_rolling_bounds(i, n, window) for i in range(n))
            ],
            dtype=float,
        )
    elif score_type == "local_var":
        scores = np.array(
            [
                np.nanvar(filled[s:e])
                for s, e in (_rolling_bounds(i, n, window) for i in range(n))
            ],
            dtype=float,
        )
    elif score_type == "residual":
        if y_pred is None:
            raise ValueError("score_type='residual' requires y_pred.")
        pred = np.asarray(y_pred, dtype=float).reshape(-1)
        if len(pred) != n:
            raise ValueError("y_pred must have the same length as y.")
        pred = np.where(np.isfinite(pred), pred, np.nanmedian(pred))
        scores = np.abs(filled - pred)
    elif score_type == "standardized_residual":
        if y_pred is None or y_std is None:
            raise ValueError("score_type='standardized_residual' requires y_pred and y_std.")
        pred = np.asarray(y_pred, dtype=float).reshape(-1)
        std = np.asarray(y_std, dtype=float).reshape(-1)
        if len(pred) != n or len(std) != n:
            raise ValueError("y_pred and y_std must have the same length as y.")
        pred = np.where(np.isfinite(pred), pred, np.nanmedian(pred))
        std = np.where(np.isfinite(std) & (std > 0), std, np.nanmedian(std[std > 0]))
        std = np.maximum(std, 1e-12)
        scores = np.abs(filled - pred) / std
    else:
        raise ValueError(f"Unsupported score_type: {score_type}")

    scores = np.asarray(scores, dtype=float).reshape(-1)
    replacement = np.nanmedian(scores[np.isfinite(scores)])
    if not np.isfinite(replacement):
        replacement = 0.0
    return np.where(np.isfinite(scores), scores, replacement)


def sequential_rank_pvalues(x: np.ndarray) -> np.ndarray:
    """Compute deterministic greater-than conformal rank p-values."""
    values = np.asarray(x, dtype=float).reshape(-1)
    pvals = np.empty(len(values), dtype=float)
    for r in range(len(values)):
        history = values[: r + 1]
        current = values[r]
        greater_or_equal = np.sum(history >= current)
        pvals[r] = greater_or_equal / float(r + 1)
    return np.clip(pvals, np.finfo(float).tiny, 1.0)


def _ks_uniform_pvalue(pvals: np.ndarray) -> float:
    pvals = np.asarray(pvals, dtype=float)
    pvals = pvals[np.isfinite(pvals)]
    if len(pvals) < 2:
        return 1.0
    return float(stats.kstest(pvals, "uniform").pvalue)


def run_mcp_offline(
    scores: np.ndarray,
    alpha: float = 0.05,
    min_segment: int = 20,
    combine_method: str = "bonferroni",
) -> dict[str, Any]:
    """Run a simplified MCP-style offline localization procedure.

    This approximates the MCP intuition by testing whether each side of a
    candidate split has sequential rank p-values compatible with Uniform(0, 1).
    It is not a full optimized reproduction of the published MCP algorithm.
    """
    x = np.asarray(scores, dtype=float).reshape(-1)
    n = len(x)
    if n < 2 * min_segment + 1:
        raise ValueError("n must be larger than 2 * min_segment.")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1).")

    candidates = np.arange(min_segment, n - min_segment + 1, dtype=int)
    full_pvals = np.full(n, np.nan, dtype=float)
    left_all = sequential_rank_pvalues(x)
    right_all = sequential_rank_pvalues(x[::-1])[::-1]

    for t in candidates:
        left_rank_p = left_all[:t]
        right_rank_p = right_all[t:]
        p_left = _ks_uniform_pvalue(left_rank_p)
        p_right = _ks_uniform_pvalue(right_rank_p)
        p_min = min(p_left, p_right)

        if combine_method == "bonferroni":
            p_t = min(1.0, 2.0 * p_min)
        elif combine_method == "min_independent":
            p_t = 1.0 - (1.0 - p_min) ** 2
        else:
            raise ValueError(f"Unsupported combine_method: {combine_method}")
        full_pvals[t] = p_t

    candidate_pvals = full_pvals[candidates]
    confidence_set = candidates[candidate_pvals > alpha]
    tau_hat = int(candidates[int(np.nanargmax(candidate_pvals))])

    if len(confidence_set) == 0:
        ci_left = None
        ci_right = None
    else:
        ci_left = int(np.min(confidence_set))
        ci_right = int(np.max(confidence_set))

    return {
        "p_values": full_pvals,
        "candidates": candidates,
        "confidence_set": confidence_set,
        "ci_left": ci_left,
        "ci_right": ci_right,
        "tau_hat": tau_hat,
        "alpha": alpha,
        "min_segment": min_segment,
        "combine_method": combine_method,
    }


def plot_mcp_result(
    y: np.ndarray,
    result: dict[str, Any],
    true_tau: int | None = None,
    detector_tau: int | None = None,
    title: str | None = None,
    save_path: str | Path | None = None,
) -> None:
    """Plot an offline MCP-style localization result."""
    values = np.asarray(y, dtype=float).reshape(-1)
    t_grid = np.arange(len(values))
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

    axes[0].plot(t_grid, values, color="black", linewidth=1.0)
    if true_tau is not None:
        axes[0].axvline(true_tau, color="tab:green", linestyle="--", label="true tau")
    if detector_tau is not None:
        axes[0].axvline(detector_tau, color="tab:orange", linestyle=":", label="detector tau")
    if result.get("ci_left") is not None:
        axes[0].axvspan(
            result["ci_left"],
            result["ci_right"],
            color="tab:blue",
            alpha=0.15,
            label="confidence interval",
        )
    axes[0].set_ylabel("y")
    axes[0].legend(loc="best")
    axes[0].set_title(title or "Offline MCP-style changepoint localization")

    p_values = np.asarray(result["p_values"], dtype=float)
    axes[1].plot(t_grid, p_values, color="tab:blue", linewidth=1.2)
    accepted = np.asarray(result.get("confidence_set", []), dtype=int)
    if len(accepted) > 0:
        axes[1].scatter(
            accepted,
            p_values[accepted],
            s=14,
            color="tab:green",
            label="accepted candidates",
            zorder=3,
        )
    axes[1].axhline(result["alpha"], color="tab:red", linestyle="--", label="alpha")
    axes[1].axvline(result["tau_hat"], color="tab:purple", linestyle="-.", label="tau_hat")
    axes[1].set_xlabel("time index")
    axes[1].set_ylabel("combined p-value")
    axes[1].set_ylim(-0.02, 1.02)
    axes[1].legend(loc="best")

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=300)
    plt.close(fig)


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


def compute_prefix_suffix_modes(
    predictions: np.ndarray,
    num_classes: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute prefix and suffix modal labels using notebook-style counts."""
    labels = np.asarray(predictions, dtype=int).reshape(-1)
    n = len(labels)
    prefix_modes = np.zeros(n, dtype=int)
    suffix_modes = np.zeros(n, dtype=int)

    counts = np.zeros(num_classes, dtype=int)
    for i, label in enumerate(labels):
        if 0 <= label < num_classes:
            counts[label] += 1
        prefix_modes[i] = int(np.argmax(counts))

    counts = np.zeros(num_classes, dtype=int)
    for i in range(n - 1, -1, -1):
        label = labels[i]
        if 0 <= label < num_classes:
            counts[label] += 1
        suffix_modes[i] = int(np.argmax(counts))

    return prefix_modes, suffix_modes


def make_classification_row_functions(
    predictions: np.ndarray,
    probabilities: np.ndarray,
    num_classes: int,
    eps: float = 1e-12,
) -> tuple[Callable[[int, int], np.ndarray | None], Callable[[int, int], np.ndarray | None]]:
    """
    Generic classification MCP score.

    This only accepts already computed predictions and probability matrix.
    Do not import torch or any ML library.

    probabilities shape: (n, num_classes)
    predictions shape: (n,)
    """
    labels = np.asarray(predictions, dtype=int).reshape(-1)
    probs = np.asarray(probabilities, dtype=float)
    if probs.ndim != 2 or probs.shape[0] != len(labels) or probs.shape[1] != num_classes:
        raise ValueError("probabilities must have shape (n, num_classes).")

    n = len(labels)
    prefix_mode, suffix_mode = compute_prefix_suffix_modes(labels, num_classes)
    probs = np.maximum(probs, eps)

    def left_row_fn(t: int, r: int) -> np.ndarray | None:
        if t + 1 >= n:
            return np.array([1.0], dtype=float)
        ref_left = suffix_mode[t + 1]
        idx = np.arange(0, r + 1)
        baseline_labels = prefix_mode[: r + 1]
        numerator = probs[idx, baseline_labels]
        denominator = probs[idx, ref_left]
        return numerator / np.maximum(denominator, eps)

    def right_row_fn(t: int, r: int) -> np.ndarray | None:
        ref_right = prefix_mode[t]
        idx = np.arange(r, n)
        baseline_labels = suffix_mode[r:]
        numerator = probs[idx, baseline_labels]
        denominator = probs[idx, ref_right]
        return numerator / np.maximum(denominator, eps)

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


def plot_full_mcp_result(
    y: np.ndarray,
    result: dict[str, Any],
    true_tau: int | None = None,
    title: str | None = None,
    save_path: str | Path | None = None,
) -> None:
    """
    Plot full MCP results with zero-based candidate indexing.

    The confidence envelope is shaded, while accepted markers show the actual
    set when it is disconnected.
    """
    values = np.asarray(y, dtype=float).reshape(-1)
    t_grid = np.arange(len(values))
    candidates = np.asarray(result["candidates"], dtype=int)
    p_values = np.asarray(result["p_values"], dtype=float)

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=False)
    axes[0].plot(t_grid, values, color="black", linewidth=1.0)
    if true_tau is not None:
        axes[0].axvline(true_tau, color="tab:green", linestyle="--", label="true tau")
    if result.get("ci_left") is not None:
        axes[0].axvspan(
            result["ci_left"],
            result["ci_right"],
            color="tab:blue",
            alpha=0.12,
            label="confidence envelope",
        )
    axes[0].set_ylabel("y")
    axes[0].set_title(title or "Full MCP changepoint localization")
    axes[0].legend(loc="best")

    axes[1].plot(candidates, p_values, color="tab:blue", linewidth=1.2)
    accepted = np.asarray(result.get("confidence_set", []), dtype=int)
    if len(accepted) > 0:
        candidate_to_pos = {int(c): i for i, c in enumerate(candidates)}
        accepted_valid = []
        accepted_positions = []
        for candidate in accepted:
            position = candidate_to_pos.get(int(candidate))
            if position is not None:
                accepted_valid.append(int(candidate))
                accepted_positions.append(position)
        accepted_valid = np.asarray(accepted_valid, dtype=int)
        accepted_positions = np.asarray(accepted_positions, dtype=int)
        axes[1].scatter(
            accepted_valid,
            p_values[accepted_positions],
            s=14,
            color="tab:green",
            label="accepted candidates",
            zorder=3,
        )
    axes[1].axhline(result["alpha"], color="tab:red", linestyle="--", label="alpha")
    axes[1].axvline(result["tau_hat"], color="tab:purple", linestyle="-.", label="tau_hat")
    axes[1].set_xlabel("candidate changepoint")
    axes[1].set_ylabel("combined p-value")
    axes[1].set_ylim(-0.02, 1.02)
    axes[1].legend(loc="best")

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=300)
    plt.close(fig)


def normal_logpdf(x: np.ndarray | float, mu: float, sigma: float) -> np.ndarray | float:
    """Stable Gaussian log-density for scalar or array inputs."""
    if sigma <= 0:
        raise ValueError("sigma must be positive.")
    z = (np.asarray(x) - mu) / sigma
    out = -0.5 * z**2 - math.log(sigma) - 0.5 * math.log(2.0 * math.pi)
    if np.isscalar(x):
        return float(out)
    return out


def cusum_alarm_known_gaussian(
    y: np.ndarray,
    mu0: float,
    mu1: float,
    sigma: float = 1.0,
    threshold: float = 8.0,
) -> dict[str, Any]:
    """Run a one-sided CUSUM detector for a known Gaussian mean shift."""
    values = np.asarray(y, dtype=float).reshape(-1)
    llr = normal_logpdf(values, mu1, sigma) - normal_logpdf(values, mu0, sigma)
    cusum_path = np.empty(len(values), dtype=float)
    running = 0.0
    tau_alarm: int | None = None

    for i, val in enumerate(llr):
        running = max(0.0, running + float(val))
        cusum_path[i] = running
        if tau_alarm is None and running >= threshold:
            tau_alarm = i

    return {"tau_alarm": tau_alarm, "cusum_path": cusum_path, "llr": llr}


def estimate_cusum_survival_under_null(
    max_time: int,
    mu0: float,
    mu1: float,
    sigma: float,
    threshold: float,
    n_null_sims: int = 200,
    seed: int | None = None,
) -> np.ndarray:
    """
    Estimate r_t = P_{F0,infty}(tau >= t) for t = 0,...,max_time.

    Simulations use no-change Gaussian streams from N(mu0, sigma^2). The
    returned array is smoothed as
    r_hat[t] = (1 + count_tau_ge_t) / (n_null_sims + 1).
    """
    if max_time < 0:
        raise ValueError("max_time must be nonnegative.")
    if n_null_sims < 1:
        raise ValueError("n_null_sims must be at least 1.")

    rng = np.random.default_rng(seed)
    counts = np.zeros(max_time + 1, dtype=float)
    t_grid = np.arange(max_time + 1)

    for _ in range(n_null_sims):
        z = rng.normal(mu0, sigma, size=max_time + 1)
        alarm = cusum_alarm_known_gaussian(z, mu0, mu1, sigma, threshold)
        null_tau = alarm["tau_alarm"]
        if null_tau is None:
            null_tau = max_time + 1
        counts += null_tau >= t_grid

    lower = 1.0 / float(n_null_sims + 1)
    r_hat = (1.0 + counts) / float(n_null_sims + 1)
    return np.clip(r_hat, lower, 1.0)


def _max_suffix_sum(values: np.ndarray) -> float:
    if len(values) == 0:
        return 0.0
    suffix = np.cumsum(values[::-1])
    return float(max(0.0, np.max(suffix)))


def _max_prefix_sum(values: np.ndarray) -> float:
    if len(values) == 0:
        return 0.0
    prefix = np.cumsum(values)
    return float(max(0.0, np.max(prefix)))


def run_post_detection_gaussian(
    y: np.ndarray,
    tau_alarm: int,
    mu0: float,
    mu1: float,
    sigma: float = 1.0,
    alpha: float = 0.1,
    min_segment: int = 5,
    cusum_threshold: float | None = None,
    use_rt_threshold: bool = False,
    n_null_sims: int = 200,
    seed: int | None = None,
) -> dict[str, Any]:
    """Run a simplified known-Gaussian post-detection confidence set.

    This is an educational version inspired by the Saha-Ramdas test inversion
    logic. It is not a full implementation of all e-process or composite-class
    procedures in the paper.
    """
    values = np.asarray(y, dtype=float).reshape(-1)
    if tau_alarm < 0 or tau_alarm >= len(values):
        raise ValueError("tau_alarm must be a valid zero-based index.")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1).")
    if min_segment < 1:
        raise ValueError("min_segment must be at least 1.")
    if use_rt_threshold and cusum_threshold is None:
        raise ValueError("cusum_threshold is required when use_rt_threshold=True.")
    if use_rt_threshold and n_null_sims < 1:
        raise ValueError("n_null_sims must be at least 1.")

    candidates = np.arange(min_segment, tau_alarm + 1, dtype=int)
    if len(candidates) == 0:
        raise ValueError("No valid candidates; reduce min_segment or use a later alarm.")

    llr = normal_logpdf(values[: tau_alarm + 1], mu1, sigma) - normal_logpdf(
        values[: tau_alarm + 1], mu0, sigma
    )
    log_m = np.empty(len(candidates), dtype=float)

    for k, t in enumerate(candidates):
        left_evidence = _max_suffix_sum(llr[:t])
        right_evidence = _max_prefix_sum(-llr[t : tau_alarm + 1])
        log_m[k] = max(left_evidence, right_evidence)

    if use_rt_threshold:
        r_hat = estimate_cusum_survival_under_null(
            max_time=tau_alarm,
            mu0=mu0,
            mu1=mu1,
            sigma=sigma,
            threshold=float(cusum_threshold),
            n_null_sims=n_null_sims,
            seed=seed,
        )
        log_thresholds = np.log(2.0 / (alpha * r_hat[candidates]))
        log_threshold: float | None = None
    else:
        r_hat = None
        log_threshold = math.log(2.0 / alpha)
        log_thresholds = np.full(len(candidates), log_threshold, dtype=float)

    confidence_set = candidates[log_m < log_thresholds]
    tau_hat = int(candidates[int(np.argmin(log_m))])

    if len(confidence_set) == 0:
        ci_left = None
        ci_right = None
    else:
        ci_left = int(np.min(confidence_set))
        ci_right = int(np.max(confidence_set))

    return {
        "candidates": candidates,
        "log_M": log_m,
        "log_threshold": log_threshold,
        "log_thresholds": log_thresholds,
        "confidence_set": confidence_set,
        "ci_left": ci_left,
        "ci_right": ci_right,
        "tau_hat": tau_hat,
        "alpha": alpha,
        "tau_alarm": int(tau_alarm),
        "use_rt_threshold": use_rt_threshold,
        "n_null_sims": n_null_sims,
        "r_hat": r_hat,
    }


def plot_post_detection_result(
    y: np.ndarray,
    result: dict[str, Any],
    true_tau: int | None = None,
    title: str | None = None,
    save_path: str | Path | None = None,
) -> None:
    """Plot a post-detection sequential localization result."""
    tau_alarm = int(result["tau_alarm"])
    values = np.asarray(y, dtype=float).reshape(-1)[: tau_alarm + 1]
    t_grid = np.arange(len(values))
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=False)

    axes[0].plot(t_grid, values, color="black", linewidth=1.0)
    if true_tau is not None:
        axes[0].axvline(true_tau, color="tab:green", linestyle="--", label="true tau")
    axes[0].axvline(tau_alarm, color="tab:orange", linestyle=":", label="alarm")
    if result.get("ci_left") is not None:
        axes[0].axvspan(
            result["ci_left"],
            result["ci_right"],
            color="tab:blue",
            alpha=0.15,
            label="confidence interval",
        )
    axes[0].set_ylabel("y")
    axes[0].legend(loc="best")
    axes[0].set_title(title or "Sequential post-detection changepoint localization")

    candidates = np.asarray(result["candidates"], dtype=int)
    log_m = np.asarray(result["log_M"], dtype=float)
    axes[1].plot(candidates, log_m, color="tab:blue", linewidth=1.2)
    threshold_values = result.get("log_thresholds")
    if threshold_values is not None:
        threshold_values = np.asarray(threshold_values, dtype=float)
        if len(threshold_values) > 0 and np.allclose(threshold_values, threshold_values[0]):
            axes[1].axhline(
                threshold_values[0],
                color="tab:red",
                linestyle="--",
                label="threshold",
            )
        else:
            axes[1].plot(
                candidates,
                threshold_values,
                color="tab:red",
                linestyle="--",
                label="candidate-specific threshold",
            )
    else:
        axes[1].axhline(
            result["log_threshold"],
            color="tab:red",
            linestyle="--",
            label="threshold",
        )
    accepted = np.asarray(result.get("confidence_set", []), dtype=int)
    if len(accepted) > 0:
        accepted_positions = np.searchsorted(candidates, accepted)
        valid = accepted_positions < len(candidates)
        accepted_positions = accepted_positions[valid]
        axes[1].scatter(
            accepted[valid],
            log_m[accepted_positions],
            s=14,
            color="tab:green",
            label="accepted candidates",
            zorder=3,
        )
    axes[1].axvline(result["tau_hat"], color="tab:purple", linestyle="-.", label="tau_hat")
    axes[1].set_xlabel("candidate changepoint")
    axes[1].set_ylabel("log evidence")
    axes[1].legend(loc="best")

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=300)
    plt.close(fig)


def _output_dir(args: argparse.Namespace) -> Path:
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    return out


def _ci_width(ci_left: int | None, ci_right: int | None) -> float:
    if ci_left is None or ci_right is None:
        return math.nan
    return float(ci_right - ci_left + 1)


def _contains_tau(ci_left: int | None, ci_right: int | None, tau: int) -> bool:
    return ci_left is not None and ci_right is not None and ci_left <= tau <= ci_right


def _contains_tau_in_set(confidence_set: np.ndarray, tau: int) -> bool:
    return bool(np.any(np.asarray(confidence_set, dtype=int) == int(tau)))


def run_offline_demo(args: argparse.Namespace) -> pd.DataFrame:
    """Run the offline MCP-style demo and repeated simulations."""
    out_dir = _output_dir(args)

    single = generate_gaussian_mean_shift(
        n=args.n,
        tau=args.tau,
        mu0=args.mu0,
        mu1=args.mu1,
        sigma=args.sigma,
        seed=args.seed,
    )
    if args.offline_method == "full-mcp":
        single_result = run_full_mcp_offline(
            single["y"],
            alpha=args.alpha_offline,
            score_method=args.mcp_score_method,
            mu0=args.mu0,
            mu1=args.mu1,
            sigma0=args.sigma,
            sigma1=args.sigma,
            tie_method=args.mcp_tie_method,
            seed=args.seed,
            n_jobs=args.mcp_n_jobs,
            kde_warn_n=args.mcp_kde_max_n,
        )
        single_figure_path = out_dir / f"full_mcp_single_run_{args.mcp_score_method}.png"
        plot_full_mcp_result(
            single["y"],
            single_result,
            true_tau=single["true_tau"],
            title=f"Full MCP localization ({args.mcp_score_method})",
            save_path=single_figure_path,
        )
    else:
        single_scores = make_score_series(single["y"], score_type=args.score_type)
        single_result = run_mcp_offline(
            single_scores,
            alpha=args.alpha_offline,
            min_segment=args.min_segment,
        )
        single_figure_path = out_dir / "offline_mcp_single_run.png"
        plot_mcp_result(
            single["y"],
            single_result,
            true_tau=single["true_tau"],
            title="Offline MCP-style localization on Gaussian mean shift",
            save_path=single_figure_path,
        )
    print(f"Saved offline figure: {single_figure_path}")

    rows: list[dict[str, Any]] = []
    generators = [
        (
            "gaussian_mean_shift",
            lambda seed: generate_gaussian_mean_shift(
                args.n, args.tau, args.mu0, args.mu1, args.sigma, seed
            ),
            {"mu0": args.mu0, "mu1": args.mu1, "sigma0": args.sigma, "sigma1": args.sigma},
        ),
        (
            "gaussian_variance_shift",
            lambda seed: generate_gaussian_variance_shift(
                args.n, args.tau, 0.0, args.sigma, 2.0 * args.sigma, seed
            ),
            {"mu0": 0.0, "mu1": 0.0, "sigma0": args.sigma, "sigma1": 2.0 * args.sigma},
        ),
        (
            "ar1_mean_shift",
            lambda seed: generate_ar1_mean_shift(
                args.n, args.tau, 0.0, args.mu1 - args.mu0, 0.5, args.sigma, seed
            ),
            None,
        ),
    ]

    ar_warning_printed = False
    variance_learned_warning_printed = False
    for data_type, generator, oracle_params in generators:
        for rep in range(args.n_reps):
            seed = int(args.seed + 1000 * (len(rows) + 1) + rep)
            data = generator(seed)
            try:
                use_full_mcp = (
                    args.offline_method == "full-mcp"
                    and data_type != "ar1_mean_shift"
                    and not (
                        data_type == "gaussian_variance_shift"
                        and args.mcp_score_method in {"parametric", "kde"}
                    )
                )
                if use_full_mcp:
                    params = oracle_params or {}
                    result = run_full_mcp_offline(
                        data["y"],
                        alpha=args.alpha_offline,
                        score_method=args.mcp_score_method,
                        mu0=params.get("mu0", args.mu0),
                        mu1=params.get("mu1", args.mu1),
                        sigma0=params.get("sigma0", args.sigma),
                        sigma1=params.get("sigma1", args.sigma),
                        tie_method=args.mcp_tie_method,
                        seed=seed,
                        n_jobs=args.mcp_n_jobs,
                        kde_warn_n=args.mcp_kde_max_n,
                    )
                    method = f"full_mcp_{args.mcp_score_method}"
                    score_method = args.mcp_score_method
                    tie_method = args.mcp_tie_method
                else:
                    if (
                        args.offline_method == "full-mcp"
                        and data_type == "gaussian_variance_shift"
                        and args.mcp_score_method in {"parametric", "kde"}
                        and not variance_learned_warning_printed
                    ):
                        warnings.warn(
                            "Variance-shift learned full MCP score is not implemented; "
                            "using simple abs_centered score for gaussian_variance_shift."
                        )
                        variance_learned_warning_printed = True
                    if (
                        args.offline_method == "full-mcp"
                        and data_type == "ar1_mean_shift"
                        and not ar_warning_printed
                    ):
                        warnings.warn(
                            "AR(1) violates i.i.d. MCP assumptions; using simple method "
                            "as a stress test."
                        )
                        ar_warning_printed = True
                    score_type = (
                        "abs_centered"
                        if data_type == "gaussian_variance_shift"
                        and args.score_type == "identity"
                        else args.score_type
                    )
                    scores = make_score_series(data["y"], score_type=score_type)
                    result = run_mcp_offline(
                        scores,
                        alpha=args.alpha_offline,
                        min_segment=args.min_segment,
                        combine_method="min_independent",
                    )
                    method = "simple_mcp_style"
                    score_method = score_type
                    tie_method = "not_applicable"
            except ValueError as exc:
                warnings.warn(f"Skipping offline replicate {rep} for {data_type}: {exc}")
                continue

            ci_left = result["ci_left"]
            ci_right = result["ci_right"]
            contains_true_tau_set = _contains_tau_in_set(
                result["confidence_set"], data["true_tau"]
            )
            rows.append(
                {
                    "method": method,
                    "data_type": data_type,
                    "seed": seed,
                    "n": args.n,
                    "true_tau": data["true_tau"],
                    "tau_hat": result["tau_hat"],
                    "confidence_set_size": len(result["confidence_set"]),
                    "ci_left": ci_left,
                    "ci_right": ci_right,
                    "ci_envelope_width": _ci_width(ci_left, ci_right),
                    "contains_true_tau_set": contains_true_tau_set,
                    "alpha": args.alpha_offline,
                    "score_method": score_method,
                    "tie_method": tie_method,
                }
            )

    summary = pd.DataFrame(rows)
    summary_path = out_dir / "offline_mcp_summary.csv"
    summary.to_csv(summary_path, index=False)
    print(f"Saved offline summary CSV: {summary_path}")

    print("\nOffline MCP-style summary")
    if args.offline_method == "full-mcp":
        print(
            "Full MCP mode here follows the provided notebook implementation for "
            "candidate-specific conformal p-values. It avoids heavy image/text "
            "examples and does not implement all paper extensions."
        )
    print(
        "Note: these are educational MCP-style and Saha-Ramdas-inspired "
        "demos, not full paper reproductions."
    )
    if not summary.empty:
        table = (
            summary.groupby("data_type")
            .agg(
                empirical_coverage=("contains_true_tau_set", "mean"),
                average_confidence_set_size=("confidence_set_size", "mean"),
                average_ci_envelope_width=("ci_envelope_width", "mean"),
                average_abs_localization_error=(
                    "tau_hat",
                    lambda s: float(np.mean(np.abs(s - summary.loc[s.index, "true_tau"]))),
                ),
            )
            .reset_index()
        )
        print(table.to_string(index=False))
    else:
        print("No completed simulations.")

    return summary


def run_sequential_demo(args: argparse.Namespace) -> pd.DataFrame:
    """Run the sequential post-detection demo and repeated simulations."""
    out_dir = _output_dir(args)
    post_min_segment = args.sequential_min_segment

    single = generate_gaussian_mean_shift(
        n=args.n,
        tau=args.tau,
        mu0=args.mu0,
        mu1=args.mu1,
        sigma=args.sigma,
        seed=args.seed,
    )
    alarm = cusum_alarm_known_gaussian(
        single["y"],
        mu0=args.mu0,
        mu1=args.mu1,
        sigma=args.sigma,
        threshold=args.cusum_threshold,
    )
    if alarm["tau_alarm"] is not None and alarm["tau_alarm"] >= post_min_segment:
        single_result = run_post_detection_gaussian(
            single["y"],
            alarm["tau_alarm"],
            mu0=args.mu0,
            mu1=args.mu1,
            sigma=args.sigma,
            alpha=args.alpha_sequential,
            min_segment=post_min_segment,
            cusum_threshold=args.cusum_threshold,
            use_rt_threshold=args.use_rt_threshold,
            n_null_sims=args.sequential_n_null_sims,
            seed=args.seed + 900000,
        )
        plot_post_detection_result(
            single["y"],
            single_result,
            true_tau=single["true_tau"],
            title="Sequential post-detection localization on Gaussian mean shift",
            save_path=out_dir / "sequential_post_detection_single_run.png",
        )
        print(
            "Saved sequential figure: "
            f"{out_dir / 'sequential_post_detection_single_run.png'}"
        )
    else:
        warnings.warn("Single-run CUSUM did not alarm late enough to plot post-detection CI.")

    rows: list[dict[str, Any]] = []
    for rep in range(args.n_reps):
        seed = int(args.seed + 50000 + rep)
        data = generate_gaussian_mean_shift(
            n=args.n,
            tau=args.tau,
            mu0=args.mu0,
            mu1=args.mu1,
            sigma=args.sigma,
            seed=seed,
        )
        alarm = cusum_alarm_known_gaussian(
            data["y"],
            mu0=args.mu0,
            mu1=args.mu1,
            sigma=args.sigma,
            threshold=args.cusum_threshold,
        )
        tau_alarm = alarm["tau_alarm"]
        alarmed = tau_alarm is not None
        alarm_after_change = bool(alarmed and tau_alarm >= data["true_tau"])
        detection_delay = tau_alarm - data["true_tau"] if alarm_after_change else math.nan

        tau_hat = math.nan
        ci_left: int | None = None
        ci_right: int | None = None
        confidence_set_size = 0
        contains_true_tau = False
        ci_computed = False

        if alarmed and tau_alarm >= post_min_segment:
            try:
                result = run_post_detection_gaussian(
                    data["y"],
                    tau_alarm,
                    mu0=args.mu0,
                    mu1=args.mu1,
                    sigma=args.sigma,
                    alpha=args.alpha_sequential,
                    min_segment=post_min_segment,
                    cusum_threshold=args.cusum_threshold,
                    use_rt_threshold=args.use_rt_threshold,
                    n_null_sims=args.sequential_n_null_sims,
                    seed=args.seed + 900000 + rep,
                )
                tau_hat = result["tau_hat"]
                ci_left = result["ci_left"]
                ci_right = result["ci_right"]
                confidence_set_size = len(result["confidence_set"])
                contains_true_tau = _contains_tau_in_set(
                    result["confidence_set"], data["true_tau"]
                )
                ci_computed = True
            except ValueError as exc:
                warnings.warn(f"Skipping post-detection CI for seed {seed}: {exc}")

        rows.append(
            {
                "seed": seed,
                "n": args.n,
                "true_tau": data["true_tau"],
                "tau_alarm": tau_alarm,
                "alarmed": alarmed,
                "alarm_after_change": alarm_after_change,
                "detection_delay": detection_delay,
                "tau_hat": tau_hat,
                "ci_left": ci_left,
                "ci_right": ci_right,
                "ci_width": _ci_width(ci_left, ci_right),
                "confidence_set_size": confidence_set_size,
                "ci_computed": ci_computed,
                "contains_true_tau": contains_true_tau,
                "alpha": args.alpha_sequential,
                "cusum_threshold": args.cusum_threshold,
            }
        )

    summary = pd.DataFrame(rows)
    summary_path = out_dir / "sequential_post_detection_summary.csv"
    summary.to_csv(summary_path, index=False)
    print(f"Saved sequential summary CSV: {summary_path}")

    print("\nSequential post-detection summary")
    if summary.empty:
        print("No completed simulations.")
        return summary

    after = summary[summary["alarm_after_change"] & summary["ci_computed"]]
    print(f"number of alarms: {int(summary['alarmed'].sum())}")
    print(
        "number of alarms before true change: "
        f"{int((summary['alarmed'] & ~summary['alarm_after_change']).sum())}"
    )
    print(f"number of alarms after true change: {int(summary['alarm_after_change'].sum())}")
    print(f"number of post-detection CIs computed: {int(summary['ci_computed'].sum())}")
    print(
        "Note: these are educational MCP-style and Saha-Ramdas-inspired "
        "demos, not full paper reproductions."
    )
    if args.use_rt_threshold:
        print("Sequential threshold mode: Monte Carlo r_t-adjusted log(2/(alpha r_t)).")
    else:
        print("Sequential threshold mode: simplified log(2/alpha).")
    if len(after) > 0:
        print(
            "conditional empirical coverage among alarm_after_change and ci_computed: "
            f"{after['contains_true_tau'].mean():.3f}"
        )
        print(f"average confidence set size: {after['confidence_set_size'].mean():.3f}")
        print(f"average CI envelope width: {after['ci_width'].mean():.3f}")
        print(f"average detection delay: {after['detection_delay'].mean():.3f}")
    else:
        print("conditional empirical coverage among alarm_after_change and ci_computed: nan")
        print("average confidence set size: nan")
        print("average CI envelope width: nan")
        print("average detection delay: nan")

    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Standalone educational changepoint conformal inference demos."
    )
    parser.add_argument(
        "--mode",
        choices=["offline", "sequential", "full-mcp", "all"],
        default="all",
    )
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--tau", type=int, default=250)
    parser.add_argument("--alpha-offline", type=float, default=0.05)
    parser.add_argument("--alpha-sequential", type=float, default=0.1)
    parser.add_argument("--n-reps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--score-type", default="identity")
    parser.add_argument(
        "--offline-method",
        choices=["simple", "full-mcp"],
        default="full-mcp",
    )
    parser.add_argument(
        "--mcp-score-method",
        choices=["oracle", "parametric", "kde"],
        default="oracle",
    )
    parser.add_argument(
        "--mcp-tie-method",
        choices=["randomized", "midrank", "conservative"],
        default="randomized",
    )
    parser.add_argument("--mcp-n-jobs", type=int, default=1)
    parser.add_argument("--mcp-kde-max-n", type=int, default=300)
    parser.add_argument("--min-segment", type=int, default=20)
    parser.add_argument("--mu0", type=float, default=-1.0)
    parser.add_argument("--mu1", type=float, default=1.0)
    parser.add_argument("--sigma", type=float, default=1.0)
    parser.add_argument("--cusum-threshold", type=float, default=8.0)
    parser.add_argument("--use-rt-threshold", action="store_true")
    parser.add_argument("--sequential-n-null-sims", type=int, default=200)
    parser.add_argument("--sequential-min-segment", type=int, default=1)
    parser.add_argument("--output-dir", default="output/localization")
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if args.n_reps < 1:
        raise ValueError("n_reps must be at least 1.")
    if args.min_segment < 1:
        raise ValueError("min_segment must be at least 1.")
    _validate_tau(args.n, args.tau)
    if not 0 < args.alpha_offline < 1:
        raise ValueError("alpha_offline must be in (0, 1).")
    if not 0 < args.alpha_sequential < 1:
        raise ValueError("alpha_sequential must be in (0, 1).")
    if args.sigma <= 0:
        raise ValueError("sigma must be positive.")
    if args.cusum_threshold <= 0:
        raise ValueError("cusum_threshold must be positive.")
    if args.sequential_min_segment < 1:
        raise ValueError("sequential_min_segment must be at least 1.")
    if args.use_rt_threshold and args.sequential_n_null_sims < 1:
        raise ValueError(
            "sequential_n_null_sims must be at least 1 when use_rt_threshold is set."
        )
    if args.mcp_kde_max_n < 1:
        raise ValueError("mcp_kde_max_n must be at least 1.")
    if args.mode in {"offline", "full-mcp", "all"} and args.offline_method == "simple":
        if args.n < 2 * args.min_segment + 1:
            raise ValueError("n must be larger than 2 * min_segment for simple offline MCP.")
    if args.mode in {"offline", "full-mcp", "all"} and args.offline_method == "full-mcp":
        if args.n < 2:
            raise ValueError("n must be at least 2 for full MCP.")


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_args(args)

    if args.mode == "full-mcp":
        args.offline_method = "full-mcp"

    if args.mode in {"offline", "full-mcp", "all"}:
        run_offline_demo(args)
    if args.mode in {"sequential", "all"}:
        run_sequential_demo(args)


if __name__ == "__main__":
    main()
