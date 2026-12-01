"""
Task 4: Controlled Synthetic Studies

Two sub-experiments that use synthetic series with **known** switch points to
(i) confirm that adaptive methods react as predicted by theory, and
(ii) disentangle the distinct effects of mean shifts and variance shifts on
    interval calibration.

Experiment 1 – Heaviside mean shift
    Piecewise-constant signal, single mean shift at t=250, constant variance.
    Validates the basic ACI adaptation loop under the simplest possible regime
    change.

Experiment 2 – AR(1) variance shift
    Two representative settings: (V1,V2)=(1.0,0.5) and (3.0,3.0).

Output: output/task4_variance/
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from pathlib import Path
import argparse

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
HERE = os.path.dirname(__file__)
PROJ_ROOT = os.path.abspath(os.path.join(HERE, ".."))
if PROJ_ROOT not in sys.path:
    sys.path.insert(0, PROJ_ROOT)

OUTPUT_DIR = Path("output/task4_variance")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Imports from project utilities
# ---------------------------------------------------------------------------
from experiments.utils.ds3m_utils import (
    load_ds3m_data, load_ds3m_model, forecast, get_full_d_argmax,
)
from experiments.utils.acp_utils import (
    aci_intervals, agaci_intervals, run_other_cp_methods,
)

# Soft red-blue colormap (consistent with Task 2)
CUSTOM_CMAP = LinearSegmentedColormap.from_list(
    'soft_redblue', ['#6090c0', '#d67575'], N=256,
)

# ---------------------------------------------------------------------------
# Shared plotting style
# ---------------------------------------------------------------------------
METHOD_COLORS = {
    'Naive':    '#95a5a6',
    'Gaussian': '#3498db',
    'CP':       '#2ecc71',
    'EnbPI':    '#9b59b6',
    'ACI':      '#e67e22',
    'AgACI':    '#e74c3c',
}

# ===================================================================
# Helper: build DS3M args object
# ===================================================================
class DS3MArgs:
    """Lightweight namespace expected by ds3m_utils / acp_utils."""
    def __init__(self, problem, args):
        self.problem = problem
        self.seed = args.seed
        self.data_dir = None
        self.aci_train_size = args.aci_train_size
        self.alpha = args.alpha
        self.tab_gamma = args.tab_gamma
        self.aci_gamma = args.aci_gamma


# ===================================================================
# Core pipeline: load DS3M, run UQ methods, collect results
# ===================================================================
def run_uq_pipeline(dataname, args):
    """
    Run DS3M + all UQ methods for *dataname*.

    Returns
    -------
    results : dict with the series, regimes, and intervals needed for plotting
    None on failure.
    """
    ds3m_args = DS3MArgs(dataname, args)

    # ---- load DS3M ----
    try:
        ds = load_ds3m_data(ds3m_args)
        model = load_ds3m_model(
            ds["directoryBest"],
            ds["x_dim"], ds["y_dim"], ds["h_dim"], ds["z_dim"],
            ds["d_dim"], ds["n_layers"], ds["learning_rate"],
            ds["device"], bidirection=ds.get("bidirection", False),
        )
        forecast_result = forecast(
            model, ds["testX"], ds["testY"],
            ds["moments"], ds["d_dim"], ds["means"], ds["trend"],
            ds["test_len"], ds["freq"], ds["RawDataOriginal"],
            remove_mean=ds["remove_mean"],
            remove_residual=ds["remove_residual"],
            dataname=ds.get("dataname"),
        )
        res, y_pred, y_true, _, d_argmax_test, uq, lq, _ = forecast_result
        print(f"  DS3M RMSE: {res['rmse']:.2f}")
    except Exception as e:
        print(f"  Failed to load DS3M for {dataname}: {e}")
        return None

    target_dim = int(ds.get("target_dim", 0))
    test_len = int(ds["test_len"])

    # flatten to 1-D
    y_true_1d = np.asarray(y_true)
    if y_true_1d.ndim > 1:
        y_true_1d = y_true_1d[:, target_dim]

    y_lq_ds3m = np.asarray(lq)
    y_uq_ds3m = np.asarray(uq)
    if y_lq_ds3m.ndim > 1:
        y_lq_ds3m = y_lq_ds3m[:, target_dim]
    if y_uq_ds3m.ndim > 1:
        y_uq_ds3m = y_uq_ds3m[:, target_dim]

    y_pred_1d = np.asarray(y_pred)
    if y_pred_1d.ndim > 1:
        y_pred_1d = y_pred_1d[:, target_dim]

    # full regime sequence
    try:
        d_argmax_full = get_full_d_argmax(model, ds)
        d_argmax_test = d_argmax_full[-test_len:]
    except Exception:
        pass  # keep d_argmax_test from forecast

    # ---- prepare dummy X for ACI / AgACI ----
    y_full = np.asarray(ds["data"])
    if y_full.ndim == 1:
        y_full = y_full.reshape(-1, 1)
    N = len(y_full)
    X_dummy = np.zeros((N, 1), dtype=float)
    shared_forecast = {
        "ds": ds,
        "model": model,
        "forecast_result": forecast_result,
    }

    # ---- ACI ----
    print("  Running ACI...")
    y_lowers_aci, y_uppers_aci, _, gammas_aci = aci_intervals(
        X_dummy, y_full, params_basemodel=shared_forecast, args=ds3m_args,
    )

    # ---- AgACI ----
    print("  Running AgACI...")
    agaci_results = agaci_intervals(
        X_dummy, y_full, basemodel="ds3m",
        params_basemodel=shared_forecast, args=ds3m_args,
    )
    agaci_lower = agaci_results['lower']
    agaci_upper = agaci_results['upper']
    print(f"  AgACI Coverage: {agaci_results['coverage']:.3f}, "
          f"Med.Length: {agaci_results['median_length']:.2f}")

    # ---- other CP methods ----
    print("  Running other CP methods...")
    try:
        other_cp = run_other_cp_methods(
            X_dummy, y_full,
            methods=['Gaussian', 'CP', 'EnbPI'],
            basemodel="ds3m",
            params_basemodel=shared_forecast,
            args=ds3m_args,
        )
    except Exception as e:
        raise RuntimeError("one or more comparison UQ methods failed") from e

    # ---- align to test period ----
    T0 = args.aci_train_size

    def _pad(arr):
        out = np.full(test_len, np.nan)
        out[T0:T0 + len(arr)] = arr
        return out

    agaci_lower_full = _pad(agaci_lower)
    agaci_upper_full = _pad(agaci_upper)

    # Fixed-gamma ACI (no oracle selection — fair comparison with AgACI)
    aci_gamma_target = args.aci_gamma
    gamma_values = gammas_aci[:, 0]  # first column = gamma value per expert
    best_idx = int(np.argmin(np.abs(gamma_values - aci_gamma_target)))
    print(f"  ACI fixed gamma: {float(gamma_values[best_idx])}")

    aci_lower_full = _pad(y_lowers_aci[best_idx])
    aci_upper_full = _pad(y_uppers_aci[best_idx])

    # ---- build intervals dict ----
    intervals_dict = {
        'Naive': (y_lq_ds3m, y_uq_ds3m),
        'ACI':   (aci_lower_full, aci_upper_full),
        'AgACI': (agaci_lower_full, agaci_upper_full),
    }
    for name, (lo, hi) in other_cp.items():
        intervals_dict[name] = (_pad(lo), _pad(hi))

    return dict(
        y_true=y_true_1d,
        y_pred=y_pred_1d,
        d_argmax_test=d_argmax_test,
        intervals_dict=intervals_dict,
        d_dim=ds["d_dim"],
    )


# ===================================================================
# Plotting helpers
# ===================================================================

def plot_uq_comparison(intervals_dict, y_true, y_pred, d_argmax, d_dim,
                       true_switch_idx, title, save_path):
    """
    Full time-series plot with UQ intervals for ALL methods.
    Layout: one subplot per method + a regime heatmap at the bottom.
    Each subplot shows True, DS3M Pred, and the method's interval band.
    """
    import seaborn as sns

    # Show all available methods in a fixed order
    method_order = ['Naive', 'Gaussian', 'CP', 'EnbPI', 'ACI', 'AgACI']
    methods_present = [m for m in method_order if m in intervals_dict]
    n_methods = len(methods_present)
    if n_methods == 0:
        return

    # n_methods subplots + 1 regime heatmap row
    n_rows = n_methods + 1
    height_ratios = [3] * n_methods + [1]
    fig, axes = plt.subplots(
        n_rows, 1, figsize=(14, 2.8 * n_methods + 1.2),
        sharex=True,
        gridspec_kw={'height_ratios': height_ratios, 'hspace': 0.25},
    )

    T = len(y_true)
    t = np.arange(T)

    for ax, mname in zip(axes[:n_methods], methods_present):
        lo, hi = intervals_dict[mname]
        valid = ~np.isnan(lo) & ~np.isnan(hi)

        ax.plot(t, y_true, color='black', lw=0.8, label='True')
        ax.plot(t, y_pred, color='tab:blue', lw=0.7, alpha=0.7, label='DS3M')
        ax.fill_between(t, np.where(valid, lo, np.nan),
                        np.where(valid, hi, np.nan),
                        color=METHOD_COLORS.get(mname, 'gray'),
                        alpha=0.35, label=f'{mname} interval')
        if true_switch_idx is not None:
            ax.axvline(true_switch_idx, color='red', ls='--', lw=1.5,
                       alpha=0.6)

        # compute metrics on valid region
        yt_v = y_true[valid]
        lo_v, hi_v = lo[valid], hi[valid]
        cov = float(np.mean((yt_v >= lo_v) & (yt_v <= hi_v)))
        med = float(np.median(hi_v - lo_v))
        ax.set_title(f'{mname}  (coverage={cov:.1%}, med.length={med:.1f})',
                     fontsize=11, fontweight='bold')
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3)

    # ---- regime heatmap at bottom ----
    ax_hm = axes[-1]
    arr = d_argmax.astype(float)
    if d_dim == 2:
        arr = 1 - arr
    else:
        arr = (d_dim - 1 - arr) / max(d_dim - 1, 1)
    sns.heatmap(arr.reshape(1, -1), ax=ax_hm, cbar=False,
                cmap=CUSTOM_CMAP, vmin=0, vmax=1, linewidth=0)
    n_sw = int(np.sum(np.diff(d_argmax) != 0))
    ax_hm.set_title(f'DS3M regime (switches: {n_sw})', fontsize=10)
    ax_hm.set_yticks([])
    ax_hm.set_xlabel('time', fontsize=11)
    tick_iv = max(T // 10, 1)
    ticks = np.arange(0, T, tick_iv)
    ax_hm.set_xticks(ticks)
    ax_hm.set_xticklabels(ticks, fontsize=9)

    fig.suptitle(title, fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {save_path}")


# ===================================================================
# Experiment 1: Heaviside mean shift
# ===================================================================

def run_experiment1(args):
    """
    Experiment 1: piecewise-constant (Heaviside) mean shift, constant variance.
    Dataset: Toy_exp1
    """
    print("\n" + "=" * 70)
    print("Experiment 1: Heaviside Mean Shift")
    print("=" * 70)

    dataname = "Toy_exp1"
    # Toy_exp1 changes at index 166 within the plotted 500-point test window.
    true_switch_idx = 166

    result = run_uq_pipeline(dataname, args)
    if result is None:
        print("  Experiment 1 FAILED – skipping.")
        return None

    prefix = "exp1_heaviside"

    plot_uq_comparison(
        result['intervals_dict'], result['y_true'], result['y_pred'],
        result['d_argmax_test'], result['d_dim'],
        true_switch_idx,
        title='Exp 1 – Heaviside: UQ Interval Comparison',
        save_path=OUTPUT_DIR / f"{prefix}_uq_comparison.png",
    )

    return result


# ===================================================================
# Experiment 2: AR(1) variance shift
# ===================================================================

def _exp2_dataset_name(v1, v2):
    """Build the DS3M dataset name used for exp2 AR variants."""
    return f"Toy_exp2_V1_{v1}_V2_{v2}_ar_mean-20_2"


def run_experiment2(args):
    """
    Experiment 2: AR(1) with mean + variance shift.
    Generate the two representative UQ comparison figures used in the paper.
    """
    print("\n" + "=" * 70)
    print("Experiment 2: AR(1) Variance Shift")
    print("=" * 70)

    variance_settings = [(1.0, 0.5), (3.0, 3.0)]
    true_switch_idx = 250

    for v1, v2 in variance_settings:
        dataname = _exp2_dataset_name(v1, v2)
        label = f"V1={v1}, V2={v2}"
        print(f"\n--- {label} ({dataname}) ---")

        data_dir = Path(f"Deep_Switching_State_Space_Model/data/{dataname}")
        ckpt_dir = Path(f"Deep_Switching_State_Space_Model/results/checkpoints/{dataname}")
        if not data_dir.exists():
            raise FileNotFoundError(f"data directory missing: {data_dir}")
        if not ckpt_dir.exists():
            raise FileNotFoundError(f"checkpoint directory missing: {ckpt_dir}")

        result = run_uq_pipeline(dataname, args)
        if result is None:
            raise RuntimeError(f"controlled UQ pipeline failed for {dataname}")

        prefix = f"exp2_V1_{v1}_V2_{v2}"
        plot_uq_comparison(
            result['intervals_dict'], result['y_true'], result['y_pred'],
            result['d_argmax_test'], result['d_dim'],
            true_switch_idx,
            title=f'Exp 2 – AR(1) [{label}]: UQ Comparison',
            save_path=OUTPUT_DIR / f"{prefix}_uq_comparison.png",
        )


# ===================================================================
# Main
# ===================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Task 4: Controlled Synthetic Studies",
    )

    # experiment selection
    parser.add_argument("--exp", nargs="*", default=["1", "2"],
                        choices=["1", "2"],
                        help="Which experiments to run (default: both)")

    # UQ parameters (same defaults as Task 3)
    parser.add_argument("--aci-train-size", type=int, default=30)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--tab-gamma", type=float, nargs="*",
                        default=[0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5])
    parser.add_argument("--aci-gamma", type=float, default=0.01,
                        help="Fixed gamma for single-ACI (default: 0.01, Gibbs & Candes 2021)")
    parser.add_argument("--seed", type=int, default=42)


    args = parser.parse_args()

    print("=" * 70)
    print("Task 4: Controlled Synthetic Studies")
    print("=" * 70)
    print(f"Experiments: {args.exp}")
    print("Variance settings (Exp 2): [(1.0, 0.5), (3.0, 3.0)]")
    print(f"Target coverage: {1 - args.alpha:.0%}")
    print(f"Output: {OUTPUT_DIR}")
    print("=" * 70)

    if "1" in args.exp:
        if run_experiment1(args) is None:
            raise RuntimeError("controlled experiment 1 failed")

    if "2" in args.exp:
        run_experiment2(args)

    print(f"\n{'=' * 70}")
    print(f"Done! All figures saved to: {OUTPUT_DIR}")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
