import os, json
import numpy as np
from pathlib import Path
import sys

HERE = os.path.dirname(__file__)
PROJ_ROOT = os.path.abspath(os.path.join(HERE, ".."))
if PROJ_ROOT not in sys.path:
    sys.path.insert(0, PROJ_ROOT)


# Cache alignment version — bump this whenever the forecast() alignment
# logic changes (e.g., Seattle trend fix) to invalidate stale caches.
_CACHE_ALIGNMENT_VERSION = 3  # v1 = original (Seattle bug), v2 = unified trend fix, v3 = add d_probs

CACHE_DIR = Path("cached_forecasts")
CACHE_DIR.mkdir(exist_ok=True)


def cache_path(problem: str) -> Path:
    """Generate the cache file path for the dataset.

    Includes alignment version in the filename so that stale caches
    from a previous alignment logic are automatically bypassed.
    """
    return CACHE_DIR / f"{problem}_ds3m_forecast_v{_CACHE_ALIGNMENT_VERSION}.npz"


def _legacy_cache_path(problem: str) -> Path:
    """Old cache path without version — used to detect stale caches."""
    return CACHE_DIR / f"{problem}_ds3m_forecast.npz"


def save_forecast(result_dict: dict, problem: str) -> None:
    path = cache_path(problem)
    np.savez_compressed(
        path,
        y_pred_mean=result_dict["y_pred_mean"],
        y_true=result_dict["y_true"],
        size=result_dict["size"],
        d_argmax=result_dict.get("d_argmax"),
        y_uq=result_dict.get("y_uq"),
        y_lq=result_dict.get("y_lq"),
        res_metric=json.dumps(result_dict.get("res_metric", {})),
        figdirectory=result_dict.get("figdirectory", None),
        d_dim=result_dict.get("d_dim", None),
        predict_dim=result_dict.get("predict_dim", None),
        test_len=result_dict.get("test_len", None),
        RawDataOriginal=result_dict.get("RawDataOriginal", None),
        device=result_dict.get("device", None),
        testX=result_dict.get("testX", None),
        testY=result_dict.get("testY", None),
        data=result_dict.get("data", None),
        states=result_dict.get("states", None),
        res=result_dict.get("res", None),
        moments=result_dict.get("moments", None),
        freq=result_dict.get("freq", None),
        means=result_dict.get("means", None),
        remove_mean=result_dict.get("remove_mean", False),
        remove_residual=result_dict.get("remove_residual", False),
        trend=result_dict.get("trend", None),
        z_true=result_dict.get("z_true", None),
        d_probs=result_dict.get("d_probs", None),
        cache_alignment_version=_CACHE_ALIGNMENT_VERSION,
    )
    print(f"[CACHE] forecast saved to {path}")


def load_forecast(problem: str):
    """Load cached forecast.  Returns None if no valid cache exists.

    Only loads caches matching the current alignment version.  Legacy
    (unversioned) caches are detected and a warning is printed.
    """
    path = cache_path(problem)

    # Warn about stale legacy cache
    legacy = _legacy_cache_path(problem)
    if legacy.exists() and not path.exists():
        print(f"[CACHE] WARNING: stale legacy cache found at {legacy} — "
              f"ignoring (alignment version mismatch). "
              f"Run with force_new=True or delete {legacy}.")

    if path.exists():
        data = np.load(path, allow_pickle=True)
        # Verify alignment version inside the file
        cached_version = int(data["cache_alignment_version"]) if "cache_alignment_version" in data else 1
        if cached_version != _CACHE_ALIGNMENT_VERSION:
            print(f"[CACHE] WARNING: cache version mismatch ({cached_version} vs "
                  f"{_CACHE_ALIGNMENT_VERSION}), ignoring {path}")
            return None
        print(f"[CACHE] loaded cached forecast from {path} (v{_CACHE_ALIGNMENT_VERSION})")
        return dict(
            y_pred_mean=data["y_pred_mean"],
            y_true=data["y_true"],
            size=int(data["size"]),
            d_argmax=data["d_argmax"] if "d_argmax" in data else None,
            y_uq=data["y_uq"] if "y_uq" in data else None,
            y_lq=data["y_lq"] if "y_lq" in data else None,
            res_metric=(
                json.loads(data["res_metric"].item()) if "res_metric" in data else {}
            ),
            figdirectory=data.get("figdirectory", None),
            d_dim=data.get("d_dim", None),
            predict_dim=data.get("predict_dim", None),
            test_len=data.get("test_len", None),
            RawDataOriginal=data.get("RawDataOriginal", None),
            device=data.get("device", None),
            testX=data.get("testX", None),
            testY=data.get("testY", None),
            data=data.get("data", None),
            states=data.get("states", None),
            res=data.get("res", None),
            moments=data.get("moments", None),
            freq=data.get("freq", None),
            means=data.get("means", None),
            remove_mean=data.get("remove_mean", False),
            remove_residual=data.get("remove_residual", False),
            trend=data.get("trend", None),
            z_true=data.get("z_true", None),
            d_probs=data.get("d_probs", None),
        )
    return None
