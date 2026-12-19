"""Split conformal prediction for binary classification (LAC)."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from curationverse.conformal import conformal_quantile, split_calibration
from curationverse.features import ecfp4_matrix
from curationverse.split import scaffold_split


def run_classification_pilot(
    df: pd.DataFrame,
    alpha: float = 0.1,
    seed: int = 42,
    test_size: float = 0.2,
    calib_frac: float = 0.2,
) -> dict:
    """LAC conformal pilot for binary classification under scaffold shift."""
    train, test = scaffold_split(df, test_size=test_size)
    train_fit, calib = split_calibration(train, calib_frac=calib_frac, seed=seed)

    X_fit = ecfp4_matrix(train_fit["smiles"])
    y_fit = train_fit["target"].astype(int).to_numpy()
    X_calib = ecfp4_matrix(calib["smiles"])
    y_calib = calib["target"].astype(int).to_numpy()
    X_test = ecfp4_matrix(test["smiles"])
    y_test = test["target"].astype(int).to_numpy()

    model = RandomForestClassifier(
        n_estimators=200, n_jobs=-1, random_state=seed
    )
    model.fit(X_fit, y_fit)

    p_calib = model.predict_proba(X_calib)[:, 1]
    scores = np.where(y_calib == 1, 1.0 - p_calib, p_calib)
    q = conformal_quantile(scores, alpha=alpha)

    p_test = model.predict_proba(X_test)[:, 1]
    in_1 = (1.0 - p_test) <= q
    in_0 = p_test <= q

    covered = np.where(y_test == 1, in_1, in_0)
    set_size = in_1.astype(int) + in_0.astype(int)

    pos_mask = y_test == 1
    neg_mask = y_test == 0

    return {
        "alpha": alpha,
        "target_coverage": 1.0 - alpha,
        "empirical_coverage": float(covered.mean()),
        "avg_set_size": float(set_size.mean()),
        "coverage_pos": float(covered[pos_mask].mean()) if pos_mask.sum() > 0 else float("nan"),
        "coverage_neg": float(covered[neg_mask].mean()) if neg_mask.sum() > 0 else float("nan"),
        "q_hat": float(q),
        "n_train_fit": len(train_fit),
        "n_calib": len(calib),
        "n_test": len(test),
        "n_pos_test": int(pos_mask.sum()),
        "n_neg_test": int(neg_mask.sum()),
    }


if __name__ == "__main__":
    from curationverse.curate import deduplicate, standardize
    from curationverse.data import load_bbbp

    df = load_bbbp()
    std = standardize(df)
    dedup = deduplicate(std, task="classification")

    for label, data in [("raw", df), ("std+dedup", dedup)]:
        res = run_classification_pilot(data, alpha=0.1, seed=42)
        print(
            f"[{label}] target={res['target_coverage']:.2f}  "
            f"cov={res['empirical_coverage']:.3f}  "
            f"avg_size={res['avg_set_size']:.3f}  "
            f"cov_pos={res['coverage_pos']:.3f}  "
            f"cov_neg={res['coverage_neg']:.3f}  "
            f"q={res['q_hat']:.3f}  n_test={res['n_test']}",
            flush=True,
        )
