"""Publication figure: switch-localization gallery (one window per dataset).

One representative switch window per released dataset (Toy, Sleep,
Unemployment, Electricity and Hangzhou), showing the
|DS3M residual| signal and all four localization sets (Bayes, raw MCP, bootstrap,
and candidate-wise permutation), the DS3M-inferred switch, and -- for Toy, which
has ground truth -- the true switch.  Sets are rendered as their actual connected
components rather than as the potentially misleading [min(C), max(C)] span.

Colors follow a fixed CVD-safe assignment used across all panels. Series traces
are recessive gray; line style distinguishes DS3M estimates from ground truth.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import regime_localization_experiment as rle
import calibrated_localization as clz
import mcp_localization as cp

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent          # experiments/localization/ -> repo root
OUT = PROJECT_ROOT / "output" / "localization"

C_PERM = "#e8853d"   # orange: candidate-wise permutation (ours)
C_BOOT = "#8172b3"   # purple: argmax-anchored block bootstrap
C_MCP = "#c44e52"    # red: raw MCP
C_BAYES = "#4878b0"  # blue: Bayesian
C_DS3M = "#3d8a5a"   # green: DS3M point estimate
C_TRUE = "#222222"   # near-black: ground truth
C_SERIES = "#9a9a9a" # recessive series trace

PAPER_DATASETS = ["Toy", "Sleep", "Unemployment", "Electricity", "Hangzhou"]
# Panel titles.  Override here if a dataset should be published under a
# different name than its cache key.
DISPLAY_NAMES = {}
ALPHA = 0.10
MIN_SIZE = 10

METHOD_STYLES = (
    ("Bayes", C_BAYES),
    ("MCP", C_MCP),
    ("Boot", C_BOOT),
    ("Perm", C_PERM),
)


def _toy_true_switches():
    d_true = np.loadtxt(
        PROJECT_ROOT / "Deep_Switching_State_Space_Model/data/Toy/simulation_data_nonlinear_d.csv"
    ).astype(int)
    return d_true


def _window_for(name: str, half: int = 40):
    """Pick a representative switch window; returns (signal, local positions)."""
    sig, d_argmax, switches = rle._dataset_signal_and_switches(name, signal="residual")
    sig = (sig - np.nanmean(sig)) / (np.nanstd(sig) + 1e-12)
    true_local = None
    if name == "Toy":
        d_true = _toy_true_switches()[-len(sig):]
        true_sw = np.where(np.diff(d_true) != 0)[0] + 1
        # choose a true switch with margin from the edges and from neighbors
        gaps = np.diff(np.concatenate([[0], true_sw, [len(sig)]]))
        scores = np.minimum(gaps[:-1], gaps[1:])
        s = int(true_sw[int(np.argmax(scores))])
        lo, hi = max(0, s - half), min(len(sig), s + half)
        true_local = s - lo
        ds3m_local = None
        if len(switches):
            nearest = int(switches[np.argmin(np.abs(switches - s))])
            if lo < nearest < hi:
                ds3m_local = nearest - lo
    else:
        # most isolated DS3M switch (largest margin to neighbors/edges)
        if len(switches) == 0:
            return None
        gaps = np.diff(np.concatenate([[0], switches, [len(sig)]]))
        scores = np.minimum(gaps[:-1], gaps[1:])
        s = int(switches[int(np.argmax(scores))])
        lo, hi = max(0, s - half), min(len(sig), s + half)
        ds3m_local = s - lo
    return sig[lo:hi], ds3m_local, true_local


def _set_intervals(values: np.ndarray) -> list[tuple[float, float]]:
    """Convert an integer-valued candidate set into exact connected plot runs."""
    values = np.unique(np.asarray(values, dtype=int))
    if values.size == 0:
        return []
    breaks = np.where(np.diff(values) > 1)[0] + 1
    runs = np.split(values, breaks)
    return [(float(run[0]) - 0.5, float(run[-1] - run[0] + 1)) for run in runs]


def _localization_sets(y: np.ndarray, seed: int = 7):
    """Run all four paper methods and return sets plus their search-space sizes."""
    n = len(y)

    mcp = cp.run_full_mcp_offline(
        y, alpha=ALPHA, score_method="parametric", seed=seed
    )
    boot = clz.calibrated_changepoint_set(
        y, alpha=ALPHA, min_size=MIN_SIZE, seed=seed
    )
    perm = clz.permutation_changepoint_set(
        y, alpha=ALPHA, min_size=MIN_SIZE, seed=seed
    )
    candidates, post = rle.bayesian_changepoint_posterior(y)
    bayes = rle.bayesian_hpd_set(candidates, post, 1 - ALPHA)

    # The implementations do not all use the same edge constraint.  Report each
    # set relative to its own effective candidate domain instead of pretending
    # their raw cardinalities have the same denominator.
    bayes_total = int(np.count_nonzero(post > 0))
    mcp_total = int(len(mcp["candidates"]))
    lr_total = max(0, n - 2 * MIN_SIZE + 1)
    return {
        "Bayes": (np.asarray(bayes, dtype=int), bayes_total),
        "MCP": (np.asarray(mcp["confidence_set"], dtype=int), mcp_total),
        "Boot": (np.asarray(boot["confidence_set"], dtype=int), lr_total),
        "Perm": (np.asarray(perm["confidence_set"], dtype=int), lr_total),
    }


def _draw_set_track(ax, values, total, y0, height, color, n, fontsize=4.1):
    """Draw one method's candidate set as its true connected components.

    Method identity is carried by colour + fixed row order (see the shared
    legend), so the in-panel label is only the compact count ``|C|/domain``.
    """
    intervals = _set_intervals(values)
    if intervals:
        ax.broken_barh(intervals, (y0, height), facecolors=color, alpha=0.9,
                       edgecolor="white", linewidth=0.4, zorder=4)
    else:
        ax.hlines(y0 + height / 2, 0, n - 1, color=color, lw=0.8,
                  ls=":", alpha=0.6, zorder=4)

    txt = ax.text(
        n - 1,
        y0 + height / 2,
        f"{len(values)}/{total}",
        ha="right",
        va="center",
        fontsize=fontsize,
        color=color,
        fontweight="bold",
        zorder=7,
    )
    # thin white glyph outline for legibility over the coloured bars (no box)
    txt.set_path_effects([pe.withStroke(linewidth=0.9, foreground="white")])


def make_gallery():
    """Compact switch-localization gallery, one representative switch window per
    dataset in a 2x3 grid with a single shared legend above the panels.

    Datasets whose cached forecast is unavailable are skipped automatically.
    Axis labels are shared and the four method rows keep a fixed top-to-bottom
    order (Bayes, MCP, Boot, Perm), so identity is read once from the legend.
    """
    panels = []
    for name in PAPER_DATASETS:
        try:
            w = _window_for(name)
        except FileNotFoundError:
            w = None
        if w is not None:
            panels.append((name, w))

    fig, axes = plt.subplots(2, 3, figsize=(8.0, 2.35), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.008, w_pad=0.02, hspace=0.01, wspace=0.05)
    flat = axes.ravel()
    for ax in flat:
        ax.set_visible(False)

    for ax, (name, w) in zip(flat, panels):
        ax.set_visible(True)
        y, ds3m_local, true_local = w
        n = len(y)
        method_sets = _localization_sets(y, seed=7)

        ax.plot(np.arange(n), y, color=C_SERIES, lw=0.8, zorder=1)
        ymin, ymax = float(np.min(y)), float(np.max(y))
        span = ymax - ymin + 1e-9
        track_height = 0.055 * span
        track_gap = 0.036 * span
        track_start = ymax + 0.030 * span
        # Top-to-bottom order in the finished figure is Bayes, MCP, Boot, Perm.
        for row, (label, color) in enumerate(reversed(METHOD_STYLES)):
            values, total = method_sets[label]
            y0 = track_start + row * (track_height + track_gap)
            _draw_set_track(ax, values, total, y0, track_height, color, n)
        if ds3m_local is not None:
            ax.axvline(ds3m_local, color=C_DS3M, ls=":", lw=1.3, zorder=2)
        if true_local is not None:
            ax.axvline(true_local, color=C_TRUE, ls="--", lw=1.2, zorder=3)
        title = DISPLAY_NAMES.get(name, name)
        ax.set_title(f"{title} (GT)" if true_local is not None else title,
                     fontsize=7.5, fontweight="bold", pad=0.5)
        ax.set_ylim(ymin - 0.04 * span, ymax + 0.44 * span)
        ax.set_xlim(0, n - 1)
        ax.set_xticks([0, 20, 40, 60, 80])
        ax.tick_params(labelsize=6.0, length=1.8, pad=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#b8b8b8")
            ax.spines[side].set_linewidth(0.8)

    handles = [
        Patch(color=C_BAYES, alpha=0.9, label="Bayesian HPD"),
        Patch(color=C_MCP, alpha=0.9, label="Raw MCP"),
        Patch(color=C_BOOT, alpha=0.9, label="Block bootstrap"),
        Patch(color=C_PERM, alpha=0.9, label="Cand.-wise perm. (ours)"),
        Line2D([], [], color=C_DS3M, ls=":", lw=1.4, label=r"DS$^3$M switch"),
        Line2D([], [], color=C_TRUE, ls="--", lw=1.2, label="True switch (Toy)"),
    ]
    fig.legend(
        handles=handles, loc="outside upper center", ncol=6, fontsize=6.2,
        frameon=False, handlelength=1.1, handletextpad=0.35, columnspacing=0.8,
    )

    fig.supxlabel("time (window)", fontsize=7.5)
    fig.supylabel(r"$|$DS$^3$M residual$|$ (std.)", fontsize=7.5)
    fig.savefig(OUT / "fig_localization_gallery.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT}/fig_localization_gallery.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    make_gallery()
