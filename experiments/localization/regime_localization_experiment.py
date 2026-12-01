"""Conformalized regime-switch localization: Bayesian credible set vs. MCP conformal set.

This experiment supports a new paper section: putting *distribution-free calibrated
confidence sets* on the LOCATION of regime switches (not on forecasts). We compare

  * a Bayesian single-changepoint posterior over tau  -> HPD credible set   (Bayesian)
  * the matrix-of-conformal-p-values procedure         -> confidence set     (Conformal)

Evaluation is three-tier, designed for the fact that real data has NO true regime
labels:

  Tier 1 (coverage validation): controlled synthetic shifts with known tau.
  Tier 2 (semi-synthetic):       real 1D series with an INJECTED shift at known tau.
  Tier 3 (real, unlabeled):      cached DS3M forecasts; label-free metrics only
                                 (set size, consistency with DS3M switches).

Reuses the calibrated full-MCP implementation from mcp_localization.py.
Outputs (CSV + figure) go to output/localization/.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import gammaln

import matplotlib

matplotlib.use("Agg")

import mcp_localization as cp
import calibrated_localization as clz

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent          # experiments/localization/ -> repo root
OUT_DIR = PROJECT_ROOT / "output" / "localization"
CACHE_DIR = PROJECT_ROOT / "cached_forecasts"


# ---------------------------------------------------------------------------
# Bayesian single-changepoint baseline
# ---------------------------------------------------------------------------
def _segment_log_marginal_nig(
    x: np.ndarray, mu0: float, kappa0: float, a0: float, b0: float
) -> float:
    """Log marginal likelihood of a segment under a Normal-Inverse-Gamma prior.

    Unknown segment mean AND variance -> detects both mean and variance shifts.
    x_i ~ N(mu, sigma^2),  mu | sigma^2 ~ N(mu0, sigma^2/kappa0),
    sigma^2 ~ Inv-Gamma(a0, b0).
    """
    m = x.size
    if m == 0:
        return 0.0
    xbar = float(np.mean(x))
    ss = float(np.sum((x - xbar) ** 2))
    kappa_n = kappa0 + m
    a_n = a0 + m / 2.0
    b_n = b0 + 0.5 * ss + 0.5 * (kappa0 * m / kappa_n) * (xbar - mu0) ** 2
    return (
        gammaln(a_n) - gammaln(a0)
        + a0 * math.log(b0) - a_n * math.log(b_n)
        + 0.5 * (math.log(kappa0) - math.log(kappa_n))
        - (m / 2.0) * math.log(2.0 * math.pi)
    )


def bayesian_changepoint_posterior(
    y: np.ndarray, min_size: int = 2
) -> tuple[np.ndarray, np.ndarray]:
    """Posterior over a single changepoint tau in {1, ..., n-1}.

    Returns (candidates, posterior_pmf). Uses empirical-Bayes weak priors scaled
    to the data so it is not tuned to any single dataset.
    """
    y = np.asarray(y, dtype=float).reshape(-1)
    n = y.size
    # Weak, data-scaled NIG prior (empirical Bayes on the whole series).
    mu0 = float(np.mean(y))
    var0 = float(np.var(y)) + 1e-12
    kappa0 = 0.01
    a0 = 1.0
    b0 = var0 * a0  # E[sigma^2] ~ var0
    candidates = np.arange(1, n, dtype=int)
    log_post = np.full(candidates.size, -np.inf)
    for i, tau in enumerate(candidates):
        if tau < min_size or (n - tau) < min_size:
            continue
        ll = _segment_log_marginal_nig(y[:tau], mu0, kappa0, a0, b0)
        lr = _segment_log_marginal_nig(y[tau:], mu0, kappa0, a0, b0)
        log_post[i] = ll + lr  # uniform prior on tau
    log_post -= np.max(log_post[np.isfinite(log_post)])
    post = np.exp(log_post)
    post /= post.sum()
    return candidates, post


def bayesian_hpd_set(
    candidates: np.ndarray, post: np.ndarray, level: float
) -> np.ndarray:
    """Smallest set of candidates whose posterior mass >= level (HPD credible set)."""
    order = np.argsort(post)[::-1]
    cum = np.cumsum(post[order])
    k = int(np.searchsorted(cum, level) + 1)
    k = min(k, candidates.size)
    chosen = np.sort(candidates[order[:k]])
    return chosen


# ---------------------------------------------------------------------------
# Unified single-run localization: run both methods on a 1D window
# ---------------------------------------------------------------------------
def localize_both(
    y: np.ndarray,
    alpha: float,
    true_tau: int | None,
    score_method: str = "parametric",
    seed: int | None = None,
) -> dict[str, Any]:
    """Run Bayesian HPD set and MCP conformal set on 1D signal y."""
    y = np.asarray(y, dtype=float).reshape(-1)
    n = y.size
    level = 1.0 - alpha

    # Raw conformal MCP set (heuristic baseline).
    mcp = cp.run_full_mcp_offline(y, alpha=alpha, score_method=score_method, seed=seed)
    conf_set = np.asarray(mcp["confidence_set"], dtype=int)
    conf_tau = int(mcp["tau_hat"])

    # Bootstrap-calibrated set (fast conformal variant).
    calr = clz.calibrated_changepoint_set(y, alpha=alpha, seed=seed)
    cal_set = np.asarray(calr["confidence_set"], dtype=int)
    cal_tau = int(calr["tau_hat"])

    # Per-candidate block-permutation set (primary method: each candidate is
    # calibrated under its own null; exact under within-segment exchangeability).
    permr = clz.permutation_changepoint_set(y, alpha=alpha, seed=seed)
    perm_set = np.asarray(permr["confidence_set"], dtype=int)
    perm_tau = int(permr["tau_hat"])

    # Bayesian HPD set.
    cand, post = bayesian_changepoint_posterior(y)
    bayes_set = bayesian_hpd_set(cand, post, level)
    bayes_tau = int(cand[int(np.argmax(post))])

    def _contains(s: np.ndarray, t: int | None) -> bool | None:
        if t is None:
            return None
        return bool(np.any(s == t))

    return {
        "n": n,
        "true_tau": true_tau,
        "conf_tau_hat": conf_tau,
        "conf_set_size": int(conf_set.size),
        "conf_contains": _contains(conf_set, true_tau),
        "conf_err": None if true_tau is None else abs(conf_tau - true_tau),
        "cal_tau_hat": cal_tau,
        "cal_set_size": int(cal_set.size),
        "cal_contains": _contains(cal_set, true_tau),
        "cal_err": None if true_tau is None else abs(cal_tau - true_tau),
        "perm_tau_hat": perm_tau,
        "perm_set_size": int(perm_set.size),
        "perm_contains": _contains(perm_set, true_tau),
        "perm_err": None if true_tau is None else abs(perm_tau - true_tau),
        "bayes_tau_hat": bayes_tau,
        "bayes_set_size": int(bayes_set.size),
        "bayes_contains": _contains(bayes_set, true_tau),
        "bayes_err": None if true_tau is None else abs(bayes_tau - true_tau),
        "_conf_set": conf_set,
        "_cal_set": cal_set,
        "_perm_set": perm_set,
        "_bayes_set": bayes_set,
        "_post": post,
        "_cand": cand,
    }


# ---------------------------------------------------------------------------
# Tier 1: coverage validation on controlled synthetic shifts
# ---------------------------------------------------------------------------
def run_tier1(
    n: int = 200,
    tau: int = 90,
    n_seeds: int = 80,
    alpha: float = 0.10,
    base_seed: int = 1000,
) -> pd.DataFrame:
    gens = {
        "mean_shift": lambda s: cp.generate_gaussian_mean_shift(
            n, tau, mu0=0.0, mu1=1.0, sigma=1.0, seed=s
        ),
        "variance_shift": lambda s: cp.generate_gaussian_variance_shift(
            n, tau, mu=0.0, sigma0=1.0, sigma1=2.0, seed=s
        ),
        "ar1_mean_shift": lambda s: cp.generate_ar1_mean_shift(
            n, tau, seed=s
        ),
    }
    rows = []
    for dtype, gen in gens.items():
        for j in range(n_seeds):
            seed = base_seed + j
            data = gen(seed)
            r = localize_both(data["y"], alpha, tau, score_method="parametric", seed=seed)
            rows.append({"tier": "tier1", "data_type": dtype, "seed": seed, "alpha": alpha, **_clean(r)})
    df = pd.DataFrame(rows)
    return df


# ---------------------------------------------------------------------------
# Tier 2: semi-synthetic injected shifts on real 1D series
# ---------------------------------------------------------------------------
def _load_real_residuals(name: str) -> np.ndarray:
    """Load a cached DS3M forecast and return the 1D forecast-residual series.

    residual_t = y_true_t - y_pred_mean_t on the first forecast horizon. Within a
    regime these are ~iid (exchangeable); a regime switch DS3M lags on produces a
    transient burst. This is the same residual object AgACI calibrates, so it is
    the natural signal for conformal switch localization.
    """
    d = np.load(CACHE_DIR / f"{name}_ds3m_forecast_v3.npz", allow_pickle=True)
    y_true = np.asarray(d["y_true"], dtype=float)
    y_pred = np.asarray(d["y_pred_mean"], dtype=float)
    col = 0
    res = (y_true[:, col] - y_pred[:, col]) if y_true.ndim == 2 else (y_true - y_pred).reshape(-1)
    return res


def run_tier2(
    bases=("Unemployment", "Sleep"),
    seg_len: int = 150,
    n_seeds: int = 40,
    alpha: float = 0.10,
    base_seed: int = 7000,
) -> pd.DataFrame:
    """Inject a known shift into REAL DS3M residual noise (realistic marginal, known tau)."""
    rows = []
    for base in bases:
        try:
            res = _load_real_residuals(base)
        except Exception as exc:  # noqa: BLE001
            print(f"  [tier2] skip {base}: {exc}")
            continue
        sig = (res - np.mean(res)) / (np.std(res) + 1e-12)
        for shift_kind in ("mean", "variance"):
            for j in range(n_seeds):
                seed = base_seed + j
                rng = np.random.default_rng(seed)
                if sig.size < seg_len + 5:
                    continue
                start = rng.integers(0, sig.size - seg_len)
                window = sig[start : start + seg_len].copy()
                tau = seg_len // 2 + int(rng.integers(-20, 21))
                if shift_kind == "mean":
                    window[tau:] += 1.5
                else:
                    window[tau:] *= 2.0
                r = localize_both(window, alpha, tau, score_method="parametric", seed=seed)
                rows.append({
                    "tier": "tier2", "data_type": f"{base}_{shift_kind}",
                    "base": base, "shift_kind": shift_kind, "seed": seed,
                    "alpha": alpha, **_clean(r)
                })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Tier 3: real unlabeled data from cached DS3M forecasts (label-free metrics)
# ---------------------------------------------------------------------------
def _dataset_signal_and_switches(name: str, signal: str = "residual"):
    """Return (signal_1d, d_argmax, switch_indices) from a cached DS3M forecast.

    signal="residual": |forecast residual| burst signal (exchangeable within regime).
    signal="raw":      raw observed series (regime shift visible but autocorrelated).
    """
    d = np.load(CACHE_DIR / f"{name}_ds3m_forecast_v3.npz", allow_pickle=True)
    y_true = np.asarray(d["y_true"], dtype=float)  # (T, H)
    y_pred = np.asarray(d["y_pred_mean"], dtype=float)
    col = 0
    if signal == "residual":
        raw = (y_true[:, col] - y_pred[:, col]) if y_true.ndim == 2 else (y_true - y_pred).reshape(-1)
        sig = np.abs(raw)
    else:
        sig = y_true[:, col] if y_true.ndim == 2 else y_true.reshape(-1)
    d_argmax = np.asarray(d["d_argmax"]).reshape(-1).astype(int)
    switches = np.where(np.diff(d_argmax) != 0)[0] + 1
    return sig, d_argmax, switches


def run_tier3(
    datasets=("Toy", "Unemployment", "Sleep", "Hangzhou", "Electricity"),
    half_window: int = 40,
    alpha: float = 0.10,
    max_switches: int = 30,
) -> pd.DataFrame:
    rows = []
    for name in datasets:
        try:
            sig, d_argmax, switches = _dataset_signal_and_switches(name)
        except Exception as exc:  # noqa: BLE001
            print(f"  [tier3] skip {name}: {exc}")
            continue
        sig = (sig - np.nanmean(sig)) / (np.nanstd(sig) + 1e-12)
        n_used = 0
        for s in switches:
            if n_used >= max_switches:
                break
            lo = max(0, s - half_window)
            hi = min(sig.size, s + half_window)
            window = sig[lo:hi]
            if window.size < 10 or not np.all(np.isfinite(window)):
                continue
            local_tau = s - lo  # DS3M switch position within window (reference, not truth)
            r = localize_both(window, alpha, None, score_method="parametric", seed=int(s))
            # Compare all methods on the same admissible candidate domain.  The
            # native Bayes/MCP implementations allow candidates closer to the
            # edges than the LR-based Boot/Perm methods (min_size=10).
            def _common_domain(values: np.ndarray) -> np.ndarray:
                values = np.asarray(values, dtype=int)
                return values[(values >= 10) & ((window.size - values) >= 10)]

            conf_set = _common_domain(r["_conf_set"])
            cal_set = _common_domain(r["_cal_set"])
            perm_set = _common_domain(r["_perm_set"])
            bayes_set = _common_domain(r["_bayes_set"])
            common_candidates = max(0, int(window.size) - 2 * 10 + 1)
            # Internal consistency: does each set contain the DS3M reference switch?
            conf_brackets = bool(np.any(conf_set == local_tau)) if conf_set.size else False
            cal_brackets = bool(np.any(cal_set == local_tau)) if cal_set.size else False
            perm_brackets = bool(np.any(perm_set == local_tau)) if perm_set.size else False
            bayes_brackets = bool(np.any(bayes_set == local_tau)) if bayes_set.size else False
            rows.append({
                "tier": "tier3", "dataset": name, "switch_global": int(s),
                "window_n": int(window.size), "alpha": alpha,
                "common_candidates": common_candidates,
                "conf_set_size": int(conf_set.size), "cal_set_size": int(cal_set.size),
                "perm_set_size": int(perm_set.size), "bayes_set_size": int(bayes_set.size),
                "conf_nonempty": conf_set.size > 0,
                "cal_nonempty": cal_set.size > 0,
                "perm_nonempty": perm_set.size > 0,
                "bayes_nonempty": bayes_set.size > 0,
                "conf_brackets_ds3m": conf_brackets,
                "cal_brackets_ds3m": cal_brackets,
                "perm_brackets_ds3m": perm_brackets,
                "bayes_brackets_ds3m": bayes_brackets,
                "conf_tau_hat": r["conf_tau_hat"], "cal_tau_hat": r["cal_tau_hat"],
                "perm_tau_hat": r["perm_tau_hat"], "bayes_tau_hat": r["bayes_tau_hat"],
                "ds3m_switch_local": int(local_tau),
            })
            n_used += 1
    return pd.DataFrame(rows)


def _clean(r: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in r.items() if not k.startswith("_")}


# ---------------------------------------------------------------------------
# Aggregation / reporting
# ---------------------------------------------------------------------------
def summarize_labeled(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Coverage + set size + point error for tiers with ground truth."""
    g = df.groupby(group_col)
    out = pd.DataFrame({
        "n_runs": g.size(),
        "bayes_coverage": g["bayes_contains"].mean(),
        "conf_coverage": g["conf_contains"].mean(),
        "cal_coverage": g["cal_contains"].mean(),
        "perm_coverage": g["perm_contains"].mean(),
        "bayes_set_size": g["bayes_set_size"].median(),
        "conf_set_size": g["conf_set_size"].median(),
        "cal_set_size": g["cal_set_size"].median(),
        "perm_set_size": g["perm_set_size"].median(),
        "perm_err_med": g["perm_err"].median(),
    })
    return out.reset_index()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tiers", default="1,2,3")
    parser.add_argument("--alpha", type=float, default=0.10)
    parser.add_argument("--n-seeds", type=int, default=200)
    parser.add_argument("--quick", action="store_true", help="fewer seeds for a smoke test")
    parser.add_argument(
        "--tier2-bases", nargs="+", default=["Unemployment", "Sleep"],
        help="released datasets whose DS3M residuals receive the injected shift in tier 2; "
             "a dataset without a cached forecast is skipped with a message.",
    )
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tiers = set(args.tiers.split(","))
    n_seeds = 8 if args.quick else args.n_seeds

    if "1" in tiers:
        print("== Tier 1: coverage validation (synthetic, known tau) ==")
        df1 = run_tier1(n_seeds=n_seeds, alpha=args.alpha)
        df1.to_csv(OUT_DIR / "tier1_runs.csv", index=False)
        s1 = summarize_labeled(df1, "data_type")
        s1.to_csv(OUT_DIR / "tier1_summary.csv", index=False)
        print(s1.to_string(index=False))

    if "2" in tiers:
        print("\n== Tier 2: semi-synthetic injected shifts on real series ==")
        df2 = run_tier2(bases=tuple(args.tier2_bases), n_seeds=min(n_seeds, 100), alpha=args.alpha)
        if not df2.empty:
            df2.to_csv(OUT_DIR / "tier2_runs.csv", index=False)
            s2 = summarize_labeled(df2, "data_type")
            s2.to_csv(OUT_DIR / "tier2_summary.csv", index=False)
            print(s2.to_string(index=False))

    if "3" in tiers:
        print("\n== Tier 3: real unlabeled datasets (label-free metrics) ==")
        df3 = run_tier3(alpha=args.alpha)
        if not df3.empty:
            df3.to_csv(OUT_DIR / "tier3_runs.csv", index=False)
            g = df3.groupby("dataset")
            s3 = pd.DataFrame({
                "n_switches": g.size(),
                "common_candidates_med": g["common_candidates"].median(),
                "bayes_set_size_med": g["bayes_set_size"].median(),
                "conf_set_size_med": g["conf_set_size"].median(),
                "cal_set_size_med": g["cal_set_size"].median(),
                "perm_set_size_med": g["perm_set_size"].median(),
                "bayes_nonempty_rate": g["bayes_nonempty"].mean(),
                "conf_nonempty_rate": g["conf_nonempty"].mean(),
                "cal_nonempty_rate": g["cal_nonempty"].mean(),
                "perm_nonempty_rate": g["perm_nonempty"].mean(),
                "bayes_brackets_ds3m": g["bayes_brackets_ds3m"].mean(),
                "conf_brackets_ds3m": g["conf_brackets_ds3m"].mean(),
                "cal_brackets_ds3m": g["cal_brackets_ds3m"].mean(),
                "perm_brackets_ds3m": g["perm_brackets_ds3m"].mean(),
            }).reset_index()
            s3.to_csv(OUT_DIR / "tier3_summary.csv", index=False)
            print(s3.to_string(index=False))

    print(f"\nOutputs written to {OUT_DIR}")


if __name__ == "__main__":
    main()
