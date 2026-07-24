"""Bootstrap-calibrated changepoint localization confidence set.

Fixes the two failure modes of the heuristic MCP p-values:
  * under-coverage (asymptotic/rank p-values are not finite-sample exact), and
  * empty sets (all candidates rejected on autocorrelated / real signals),

by (a) using a powerful two-segment Gaussian likelihood-ratio statistic (unknown
mean AND variance per segment, so it detects variance shifts) and (b) calibrating
the LR cutoff with a BLOCK bootstrap under the fitted single-change null. The
block bootstrap preserves within-regime autocorrelation, which is what breaks the
exchangeability the plain conformal p-values assume. The set always contains the
MLE, so it is never empty.

Confidence set:  C = { tau : D(tau) <= q_{1-alpha} },
  D(tau) = 2 [ ell(tau_hat) - ell(tau) ],   ell = profile Gaussian log-likelihood,
  q_{1-alpha} = (1-alpha) quantile of D at the true change under the bootstrap null.
"""

from __future__ import annotations

import math
import numpy as np

_LOG2PI = math.log(2.0 * math.pi)


def _profile_loglik(y: np.ndarray, min_size: int) -> np.ndarray:
    """ell(tau) for tau in 1..n-1 (left = y[:tau]); -inf where a segment is too small.

    Two-segment Gaussian with per-segment MLE mean and variance.
    Constant terms independent of tau are dropped.
    """
    n = y.size
    c1 = np.concatenate([[0.0], np.cumsum(y)])
    c2 = np.concatenate([[0.0], np.cumsum(y * y)])
    taus = np.arange(1, n)
    nL = taus.astype(float)
    nR = (n - taus).astype(float)
    sumL = c1[taus]
    sqL = c2[taus]
    sumR = c1[n] - sumL
    sqR = c2[n] - sqL
    varL = np.maximum(sqL / nL - (sumL / nL) ** 2, 1e-12)
    varR = np.maximum(sqR / nR - (sumR / nR) ** 2, 1e-12)
    ell = -0.5 * (nL * np.log(varL) + nR * np.log(varR))
    bad = (taus < min_size) | ((n - taus) < min_size)
    ell[bad] = -np.inf
    return ell


def _circular_block_resample(resid: np.ndarray, block: int, rng) -> np.ndarray:
    """Circular block bootstrap of a residual vector, preserving local dependence."""
    m = resid.size
    if m <= block or block <= 1:
        return resid[rng.integers(0, m, size=m)]
    n_blocks = int(np.ceil(m / block))
    starts = rng.integers(0, m, size=n_blocks)
    idx = (starts[:, None] + np.arange(block)[None, :]) % m
    out = resid[idx.reshape(-1)][:m]
    return out


def calibrated_changepoint_set(
    y: np.ndarray,
    alpha: float = 0.10,
    n_boot: int = 250,
    min_size: int = 10,
    block: int | None = None,
    seed: int | None = None,
    q_level: float | None = None,
) -> dict:
    """Bootstrap-calibrated changepoint confidence set. Returns dict with keys
    confidence_set (1-based tau array), tau_hat, cutoff, set_size.

    q_level: quantile of the bootstrap LR-gap used as the cutoff. Defaults to
    1-alpha; a value above 1-alpha counters the winner's-curse selection bias
    (the null is fitted at the arg-max, which overstates separation).
    """
    if q_level is None:
        # Default is mildly conservative (above 1-alpha) to counter the
        # winner's-curse selection bias from fitting the null at the arg-max.
        q_level = min(0.99, 1.0 - alpha / 2.0)
    y = np.asarray(y, dtype=float).reshape(-1)
    n = y.size
    rng = np.random.default_rng(seed)
    if block is None:
        # Data-driven block length from lag-1 autocorrelation (integrated
        # autocorrelation time of an AR(1) ~ (1+rho)/(1-rho)), so more dependent
        # signals get longer blocks. Generalizes across datasets.
        yc = y - y.mean()
        denom = float(np.sum(yc * yc)) + 1e-12
        rho1 = float(np.sum(yc[1:] * yc[:-1]) / denom)
        rho1 = min(abs(rho1), 0.95)
        iat = (1.0 + rho1) / (1.0 - rho1)
        block = int(np.clip(round(2.0 * iat), 4, max(4, n // 8)))

    ell = _profile_loglik(y, min_size)
    if not np.any(np.isfinite(ell)):
        return {"confidence_set": np.array([], dtype=int), "tau_hat": n // 2,
                "cutoff": np.nan, "set_size": 0}
    tau_hat_idx = int(np.nanargmax(ell))          # 0-based into taus (tau = idx+1)
    tau_hat = tau_hat_idx + 1
    D = 2.0 * (ell[tau_hat_idx] - ell)            # >= 0, min 0 at tau_hat

    # Fit single-change null at tau_hat; block-bootstrap residuals within segments.
    left, right = y[:tau_hat], y[tau_hat:]
    muL, muR = left.mean(), right.mean()
    rL, rR = left - muL, right - muR
    Dboot = np.empty(n_boot)
    for b in range(n_boot):
        yb = np.concatenate([
            muL + _circular_block_resample(rL, block, rng),
            muR + _circular_block_resample(rR, block, rng),
        ])
        ellb = _profile_loglik(yb, min_size)
        if not np.any(np.isfinite(ellb)):
            Dboot[b] = 0.0
            continue
        tb = int(np.nanargmax(ellb))
        # LR gap between the bootstrap MLE and the TRUE (tau_hat) location.
        Dboot[b] = 2.0 * (ellb[tb] - ellb[tau_hat_idx])
    q = float(np.quantile(Dboot, q_level))

    taus = np.arange(1, n)
    keep = np.isfinite(D) & (D <= q)
    conf = taus[keep]
    if conf.size == 0:                            # numerical safety: never empty
        conf = np.array([tau_hat], dtype=int)
    return {"confidence_set": conf.astype(int), "tau_hat": int(tau_hat),
            "cutoff": q, "set_size": int(conf.size)}


# ---------------------------------------------------------------------------
# Per-candidate block-permutation calibration (test inversion done properly)
# ---------------------------------------------------------------------------
def _blocks(m: int, block: int) -> list:
    """Partition indices 0..m-1 into contiguous blocks of ~`block` length."""
    if m <= block or block <= 1:
        return [np.arange(m)] if m > 0 else []
    n_blocks = int(np.ceil(m / block))
    return [np.arange(b * block, min((b + 1) * block, m)) for b in range(n_blocks)]


def _profile_loglik_batch(Y: np.ndarray, min_size: int) -> np.ndarray:
    """Batched profile loglik: Y is (B, n); returns (B, n-1), -inf where masked."""
    B, n = Y.shape
    c1 = np.concatenate([np.zeros((B, 1)), np.cumsum(Y, axis=1)], axis=1)
    c2 = np.concatenate([np.zeros((B, 1)), np.cumsum(Y * Y, axis=1)], axis=1)
    taus = np.arange(1, n)
    nL = taus.astype(float)[None, :]
    nR = (n - taus).astype(float)[None, :]
    sumL = c1[:, taus]
    sqL = c2[:, taus]
    sumR = c1[:, [n]] - sumL
    sqR = c2[:, [n]] - sqL
    varL = np.maximum(sqL / nL - (sumL / nL) ** 2, 1e-12)
    varR = np.maximum(sqR / nR - (sumR / nR) ** 2, 1e-12)
    ell = -0.5 * (nL * np.log(varL) + nR * np.log(varR))
    bad = (taus < min_size) | ((n - taus) < min_size)
    ell[:, bad] = -np.inf
    return ell


def permutation_changepoint_set(
    y: np.ndarray,
    alpha: float = 0.10,
    n_perm: int = 199,
    min_size: int = 10,
    block: int | None = None,
    seed: int | None = None,
) -> dict:
    """Changepoint confidence set by per-candidate test inversion.

    For each candidate tau, H0^tau: "the (single) change is exactly at tau".
    Under H0^tau each side of the split is homogeneous, so block-permuting
    WITHIN each side leaves the distribution (approximately, exactly if iid)
    invariant. The statistic is the LR gap D(tau) = 2[max_t ell(t) - ell(tau)];
    its permutation p-value is

        p_tau = (1 + #{b : D_b(tau) >= D(tau)}) / (n_perm + 1),

    exact under within-segment exchangeability (Monte Carlo permutation test).
    C = {tau : p_tau > alpha}; tau_hat has D=0 => p=1 => never empty. Unlike
    the argmax-anchored bootstrap, every candidate is calibrated under its OWN
    null, so there is no winner's-curse selection bias.
    """
    y = np.asarray(y, dtype=float).reshape(-1)
    n = y.size
    rng = np.random.default_rng(seed)
    if block is None:
        yc = y - y.mean()
        denom = float(np.sum(yc * yc)) + 1e-12
        rho1 = min(abs(float(np.sum(yc[1:] * yc[:-1]) / denom)), 0.95)
        block = int(np.clip(round(2.0 * (1.0 + rho1) / (1.0 - rho1)), 4, max(4, n // 8)))

    ell = _profile_loglik(y, min_size)
    if not np.any(np.isfinite(ell)):
        return {"confidence_set": np.array([], dtype=int), "tau_hat": n // 2,
                "set_size": 0, "p_values": None}
    ell_max = float(np.max(ell[np.isfinite(ell)]))
    tau_hat = int(np.nanargmax(ell)) + 1
    D_obs = 2.0 * (ell_max - ell)                  # D_obs[t-1] for candidate t

    taus = np.arange(1, n)
    valid = np.isfinite(ell)
    p_values = np.zeros(n - 1)
    for i, tau in enumerate(taus):
        if not valid[i]:
            continue
        # Build all permuted series for this candidate at once, then evaluate
        # the profile loglik in a single batched pass (fast path).
        idx_rows = np.empty((n_perm, n), dtype=int)
        left_blocks = _blocks(int(tau), block)
        right_blocks = _blocks(n - int(tau), block)
        for b in range(n_perm):
            if len(left_blocks) > 1:
                li = np.concatenate([left_blocks[k] for k in rng.permutation(len(left_blocks))])
            else:  # single short block: plain element permutation (iid-valid)
                li = rng.permutation(int(tau))
            if len(right_blocks) > 1:
                ri = np.concatenate([right_blocks[k] for k in rng.permutation(len(right_blocks))])
            else:
                ri = rng.permutation(n - int(tau))
            idx_rows[b, :tau] = li
            idx_rows[b, tau:] = tau + ri
        Yb = y[idx_rows]                                     # (n_perm, n)
        ellb = _profile_loglik_batch(Yb, min_size)           # (n_perm, n-1)
        db = 2.0 * (np.max(ellb, axis=1) - ellb[:, i])       # (n_perm,)
        exceed = int(np.sum(db >= D_obs[i] - 1e-12))
        p_values[i] = (1.0 + exceed) / (n_perm + 1.0)
    conf = taus[p_values > alpha]
    if conf.size == 0:
        conf = np.array([tau_hat], dtype=int)
    return {"confidence_set": conf.astype(int), "tau_hat": tau_hat,
            "set_size": int(conf.size), "p_values": p_values}
