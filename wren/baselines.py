"""Reference baselines for the regression tasks.

A model only has predictive value if it beats the naive baselines. We compare
against:

* **mean** -- always predict the training-set mean (R^2 = 0 by definition on
  train; the val R^2 shows how representative the split is).
* **linear (Ridge)** -- a regularized linear model on the same features.

Use :func:`regression_baselines` right before training a neural model and report
the model's val R^2 / MAE next to these numbers.
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score


def regression_baselines(X_train: np.ndarray, y_train: np.ndarray,
                         X_val: np.ndarray, y_val: np.ndarray,
                         target_names: Sequence[str], verbose: bool = True
                         ) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Fit naive baselines and report per-target validation R^2 and MAE.

    ``y_train`` / ``y_val`` are ``(N, n_targets)``. Returns a nested dict
    ``{baseline: {target: {"r2": ..., "mae": ...}}}``.
    """
    baselines = {
        "mean": DummyRegressor(strategy="mean"),
        "linear (Ridge)": Ridge(),
    }
    results: Dict[str, Dict[str, Dict[str, float]]] = {}

    for name, est in baselines.items():
        est.fit(X_train, y_train)
        pred = np.asarray(est.predict(X_val)).reshape(len(y_val), -1)
        results[name] = {}
        for j, tname in enumerate(target_names):
            results[name][tname] = {
                "r2": float(r2_score(y_val[:, j], pred[:, j])),
                "mae": float(mean_absolute_error(y_val[:, j], pred[:, j])),
            }

    if verbose:
        print(f"{'baseline':16s} " + "  ".join(f"{t:>22s}" for t in target_names))
        print(f"{'':16s} " + "  ".join(f"{'R2':>10s} {'MAE':>11s}" for _ in target_names))
        for name, per_t in results.items():
            cells = "  ".join(
                f"{per_t[t]['r2']:>10.3f} {per_t[t]['mae']:>11.3f}" for t in target_names
            )
            print(f"{name:16s} {cells}")

    return results
