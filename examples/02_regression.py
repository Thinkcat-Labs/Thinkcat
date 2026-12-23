"""Zero-shot regression and probabilistic outputs with ThinkcatRegressor.

Supported ``output_type`` options in ``reg.predict(X, output_type=...)`` (all returned in
the original target scale):
  - ``"mean"`` (default): Weighted point estimate across ensemble members, shape ``(n_samples,)``.
    Best general choice for squared-error metrics (RMSE / R2).
  - ``"median"``: The 0.500 quantile of the aggregated predictive distribution, shape ``(n_samples,)``.
    More robust to skewed targets or outliers (MAE).
  - ``"quantiles"``: Linearly interpolated predictive quantiles at arbitrary levels in ``(0, 1)``
    passed via ``quantiles=[...]``, shape ``(n_samples, len(quantiles))``. Ideal for prediction
    intervals (e.g. 80% or 90% coverage).
  - ``"raw"``: All 999 native predictive quantile levels (``0.001, 0.002, ..., 0.999``), shape
    ``(n_samples, 999)``. Useful for full-distribution scoring (e.g. CRPS), tail-risk analysis,
    or plotting full predictive CDF/density curves.
"""

from __future__ import annotations

import argparse

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

from thinkcat import ThinkcatRegressor


def main() -> None:
    parser = argparse.ArgumentParser(description="Thinkcat regression example")
    parser.add_argument("--size", default="small", choices=("small",), help="Model size (default: small)")
    parser.add_argument(
        "--mode",
        default=None,
        choices=("default", "fast"),
        help="Inference mode: 'default' (16 members) or 'fast' (8 members)",
    )
    parser.add_argument(
        "--checkpoint-path",
        default=None,
        help="Optional local .safetensors file or root weights directory",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Target device, e.g. 'auto', 'cpu', 'cuda:0', or 'cuda:all' (default: auto)",
    )
    args = parser.parse_args()

    X, y = load_diabetes(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=0)

    # Defaults to 16 ensemble members (mode="default"); use mode="fast" (8 members) for ~2x speedup,
    # or pass n_estimators=<int> instead of mode for a custom ensemble size.
    reg = ThinkcatRegressor(
        size=args.size,
        mode=args.mode,
        checkpoint_path=args.checkpoint_path,
        device=args.device,
        random_state=0,
    )
    reg.fit(X_tr, y_tr)

    # 1. Point estimate: mean (default, shape: (n_test,))
    mean_pred = reg.predict(X_te)  # equivalent to output_type="mean"
    print(
        f"[Mean]      RMSE={root_mean_squared_error(y_te, mean_pred):.2f} "
        f"MAE={mean_absolute_error(y_te, mean_pred):.2f} "
        f"R2={r2_score(y_te, mean_pred):.4f} "
        f"sample[:3]={np.round(mean_pred[:3], 1).tolist()}"
    )

    # 2. Point estimate: median (0.500 quantile, shape: (n_test,))
    median_pred = reg.predict(X_te, output_type="median")
    print(
        f"[Median]    RMSE={root_mean_squared_error(y_te, median_pred):.2f} "
        f"MAE={mean_absolute_error(y_te, median_pred):.2f} "
        f"R2={r2_score(y_te, median_pred):.4f} "
        f"sample[:3]={np.round(median_pred[:3], 1).tolist()}"
    )

    # 3. Custom prediction intervals: requested quantiles in (0, 1), shape: (n_test, len(quantiles))
    intervals = reg.predict(X_te, output_type="quantiles", quantiles=[0.1, 0.5, 0.9])
    coverage = float(np.mean((y_te >= intervals[:, 0]) & (y_te <= intervals[:, 2])))
    print(
        f"[Quantiles] shape={intervals.shape} 80%_interval_coverage={coverage:.3f} "
        f"sample[0](p10/p50/p90)={np.round(intervals[0], 1).tolist()}"
    )

    # 4. Full native predictive distribution: 999 quantiles from 0.001 to 0.999, shape: (n_test, 999)
    raw_quantiles = reg.predict(X_te, output_type="raw")
    print(
        f"[Raw 999q]  shape={raw_quantiles.shape} "
        f"sample[0](p001={raw_quantiles[0, 0]:.1f}, p500={raw_quantiles[0, 499]:.1f}, p999={raw_quantiles[0, -1]:.1f})"
    )


if __name__ == "__main__":
    main()
