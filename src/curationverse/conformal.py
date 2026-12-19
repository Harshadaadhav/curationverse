"""Split conformal prediction and coverage evaluation for curationverse."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor


def split_calibration(
    train: pd.DataFrame, calib_frac: float = 0.2, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Randomly split the training set into (train_fit, calibration)."""
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(train))
    n_calib = max(1, int(round(calib_frac * len(train))))
    calib_idx = perm[:n_calib]
    fit_idx = perm[n_calib:]
    return (
        train.iloc[fit_idx].reset_index(drop=True),
        train.iloc[calib_idx].reset_index(drop=True),
    )


def conformal_quantile(abs_residuals: np.ndarray, alpha: float = 0.1) -> float:
    """Split conformal quantile: ceil((n+1)*(1-alpha))/n empirical quantile."""
    n = len(abs_residuals)
    level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(abs_residuals, level))


def evaluate_coverage(
    y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray
) -> float:
    """Empirical coverage: fraction of true values inside [lower, upper]."""
    covered = (y_true >= lower) & (y_true <= upper)
    return float(covered.mean())


def run_pilot(df: pd.DataFrame, alpha: float = 0.1, seed: int = 42) -> dict:
    """Full pilot: scaffold split -> fit RF -> calibrate -> test coverage."""
    from curationverse.split import scaffold_split
    from curationverse.features import ecfp4_matrix

    train, test = scaffold_split(df, test_size=0.2)
    train_fit, calib = split_calibration(train, calib_frac=0.2, seed=seed)

    X_fit = ecfp4_matrix(train_fit["smiles"])
    X_calib = ecfp4_matrix(calib["smiles"])
    X_test = ecfp4_matrix(test["smiles"])

    model = RandomForestRegressor(
        n_estimators=200, n_jobs=-1, random_state=seed
    )
    model.fit(X_fit, train_fit["target"].to_numpy())

    calib_preds = model.predict(X_calib)
    abs_res = np.abs(calib["target"].to_numpy() - calib_preds)
    q = conformal_quantile(abs_res, alpha=alpha)

    test_preds = model.predict(X_test)
    lower = test_preds - q
    upper = test_preds + q

    coverage = evaluate_coverage(
        test["target"].to_numpy(), lower, upper
    )

    return {
        "alpha": alpha,
        "target_coverage": 1.0 - alpha,
        "empirical_coverage": coverage,
        "interval_width": float(2.0 * q),
        "n_train_fit": len(train_fit),
        "n_calib": len(calib),
        "n_test": len(test),
    }


if __name__ == "__main__":
    from curationverse.data import load_esol
    from curationverse.curate import standardize, deduplicate

    df = load_esol()
    std = standardize(df)
    dedup = deduplicate(std)

    for label, data in [("raw", df), ("std+dedup", dedup)]:
        res = run_pilot(data, alpha=0.1, seed=42)
        print(
            f"[{label}] target={res['target_coverage']:.2f}  "
            f"empirical={res['empirical_coverage']:.3f}  "
            f"width={res['interval_width']:.3f}  "
            f"n_fit={res['n_train_fit']}  n_calib={res['n_calib']}  n_test={res['n_test']}"
        )
