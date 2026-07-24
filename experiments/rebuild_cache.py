"""
Rebuild DS3M forecast cache for all datasets.

Runs DS3M forecast() for each dataset and saves to cache (v3),
which includes d_probs (soft regime probabilities).

Usage:
    python experiments/rebuild_cache.py
    python experiments/rebuild_cache.py --datasets Toy Sleep
"""

import argparse
import sys
import os
import numpy as np

HERE = os.path.dirname(__file__)
PROJ_ROOT = os.path.abspath(os.path.join(HERE, ".."))
for p in [HERE, PROJ_ROOT]:
    if p not in sys.path:
        sys.path.insert(0, p)

import matplotlib
matplotlib.use("Agg")

from experiments.utils.ds3m_utils import load_ds3m_data, load_ds3m_model, forecast
from experiments.utils.experiments_utils import save_forecast

ALL_DATASETS = ["Toy_og", "Sleep", "Unemployment", "Electricity", "Hangzhou"]


def rebuild_one(dataname: str, seed: int = 42):
    print(f"\n{'='*60}")
    print(f"Dataset: {dataname}")
    print(f"{'='*60}")

    class Args:
        problem = dataname
        seed = 42
        data_dir = None

    args = Args()
    args.seed = seed

    try:
        ds = load_ds3m_data(args)
        model = load_ds3m_model(
            ds["directoryBest"],
            ds["x_dim"], ds["y_dim"], ds["h_dim"], ds["z_dim"],
            ds["d_dim"], ds["n_layers"], ds["learning_rate"],
            ds["device"], bidirection=ds.get("bidirection", False),
        )

        res, testForecast_mean, testOriginal, size, d_argmax, uq, lq, d_probs = forecast(
            model,
            ds["testX"], ds["testY"],
            ds["moments"], ds["d_dim"],
            ds["means"], ds["trend"],
            ds["test_len"], ds["freq"],
            ds["RawDataOriginal"],
            remove_mean=ds["remove_mean"],
            remove_residual=ds["remove_residual"],
            dataname=dataname,
        )

        print(f"  RMSE: {res['rmse']:.4f}")
        print(f"  d_probs shape: {d_probs.shape}  (T={d_probs.shape[0]}, d_dim={d_probs.shape[1]})")
        print(f"  d_argmax unique regimes: {np.unique(d_argmax)}")

        res_dict = dict(
            y_pred_mean=testForecast_mean,
            y_true=testOriginal,
            size=size,
            d_argmax=d_argmax,
            d_probs=d_probs,
            y_uq=uq,
            y_lq=lq,
            res_metric=res,
            d_dim=ds["d_dim"],
            test_len=ds["test_len"],
            predict_dim=ds.get("predict_dim"),
            RawDataOriginal=ds.get("RawDataOriginal"),
            testX=ds.get("testX"),
            testY=ds.get("testY"),
            data=ds.get("data"),
            states=ds.get("states"),
            res=res,
            moments=ds.get("moments"),
            freq=ds.get("freq"),
            means=ds.get("means"),
            remove_mean=ds.get("remove_mean", False),
            remove_residual=ds.get("remove_residual", False),
            trend=ds.get("trend"),
            z_true=ds.get("z_true"),
        )
        save_forecast(res_dict, dataname)
        print(f"  Done.")
        return True

    except Exception as e:
        print(f"  FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=ALL_DATASETS)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print(f"Rebuilding cache (v3) for: {args.datasets}")
    results = {}
    for name in args.datasets:
        results[name] = rebuild_one(name, seed=args.seed)

    print(f"\n{'='*60}")
    print("Summary:")
    for name, ok in results.items():
        status = "OK" if ok else "FAILED"
        print(f"  {name:<20} {status}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
