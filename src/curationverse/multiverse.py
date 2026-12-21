"""Curation multiverse grid for curationverse."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from curationverse.conformal import conformal_quantile, evaluate_coverage
from curationverse.curate import deduplicate, standardize, strip_salts
from curationverse.features import ecfp4_matrix
from curationverse.split import scaffold_overlap, scaffold_split
from curationverse.stable import stable_key

VARIANTS = {
    "raw": lambda df: df,
    "strip": lambda df: strip_salts(df),
    "std": lambda df: standardize(df),
    "strip+std": lambda df: standardize(strip_salts(df)),
    "dedup": lambda df: deduplicate(df),
    "std+dedup": lambda df: deduplicate(standardize(df)),
    "strip+dedup": lambda df: deduplicate(strip_salts(df)),
    "strip+std+dedup": lambda df: deduplicate(standardize(strip_salts(df))),
}


def evaluate_variant(
    df: pd.DataFrame,
    n_seeds: int = 20,
    alpha: float = 0.1,
    test_size: float = 0.2,
    calib_frac: float = 0.2,
) -> dict:
    data = df.assign(_stable_key=[stable_key(s) for s in df["smiles"]]).sort_values(["_stable_key", "target", "smiles"], kind="mergesort").drop(columns="_stable_key").reset_index(drop=True)
    train, test = scaffold_split(data, test_size=test_size)
    overlap = scaffold_overlap(train, test)

    X_train = ecfp4_matrix(train["smiles"])
    y_train = train["target"].to_numpy()
    X_test = ecfp4_matrix(test["smiles"])
    y_test = test["target"].to_numpy()

    covs, widths = [], []
    for s in range(n_seeds):
        rng = np.random.RandomState(s)
        perm = rng.permutation(len(train))
        n_calib = max(1, int(round(calib_frac * len(train))))
        calib_idx = perm[:n_calib]
        fit_idx = perm[n_calib:]

        model = RandomForestRegressor(
            n_estimators=200, n_jobs=-1, random_state=s
        )
        model.fit(X_train[fit_idx], y_train[fit_idx])

        calib_res = np.abs(
            y_train[calib_idx] - model.predict(X_train[calib_idx])
        )
        q = conformal_quantile(calib_res, alpha=alpha)

        preds = model.predict(X_test)
        cov = evaluate_coverage(y_test, preds - q, preds + q)
        covs.append(cov)
        widths.append(2.0 * q)

    covs_arr = np.array(covs)
    widths_arr = np.array(widths)
    return {
        "n_rows": len(df),
        "n_train": len(train),
        "n_test": len(test),
        "n_scaffold_overlap": overlap,
        "coverage_mean": covs_arr.mean(),
        "coverage_std": covs_arr.std(ddof=1),
        "width_mean": widths_arr.mean(),
        "width_std": widths_arr.std(ddof=1),
    }


def run_grid(n_seeds: int = 20) -> pd.DataFrame:
    from curationverse.data import load_esol

    base = load_esol()
    rows = []
    for name, fn in VARIANTS.items():
        data = fn(base)
        res = evaluate_variant(data, n_seeds=n_seeds)
        res["variant"] = name
        rows.append(res)
        print(
            f"{name:16s} n={res['n_rows']:4d} test={res['n_test']:3d} "
            f"cov={res['coverage_mean']:.3f}+-{res['coverage_std']:.3f} "
            f"width={res['width_mean']:.2f}+-{res['width_std']:.2f} "
            f"overlap={res['n_scaffold_overlap']}",
            flush=True,
        )
    out = pd.DataFrame(rows).sort_values(
        "coverage_mean", ascending=False
    ).reset_index(drop=True)
    return out


if __name__ == "__main__":
    results = run_grid(n_seeds=20)
    out_dir = Path("experiments/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "esol_multiverse.parquet"
    results.to_parquet(path, index=False)
    print(f"\nSaved {path}")
