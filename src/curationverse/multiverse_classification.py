"""Curation multiverse grid for BBBP classification."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from curationverse.conformal import conformal_quantile
from curationverse.curate import deduplicate, standardize, strip_salts
from curationverse.features import ecfp4_matrix
from curationverse.split import scaffold_overlap, scaffold_split
from curationverse.stable import stable_key

VARIANTS = {
    "raw": lambda df: df,
    "strip": lambda df: strip_salts(df),
    "std": lambda df: standardize(df),
    "strip+std": lambda df: standardize(strip_salts(df)),
    "dedup": lambda df: deduplicate(df, task="classification"),
    "std+dedup": lambda df: deduplicate(standardize(df), task="classification"),
    "strip+dedup": lambda df: deduplicate(strip_salts(df), task="classification"),
    "strip+std+dedup": lambda df: deduplicate(standardize(strip_salts(df)), task="classification"),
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
    y_train = train["target"].astype(int).to_numpy()
    X_test = ecfp4_matrix(test["smiles"])
    y_test = test["target"].astype(int).to_numpy()

    pos_test = y_test == 1
    neg_test = y_test == 0

    covs, sizes, cov_pos, cov_neg = [], [], [], []
    for s in range(n_seeds):
        rng = np.random.RandomState(s)
        perm = rng.permutation(len(train))
        n_calib = max(1, int(round(calib_frac * len(train))))
        calib_idx = perm[:n_calib]
        fit_idx = perm[n_calib:]

        model = RandomForestClassifier(
            n_estimators=200, n_jobs=-1, random_state=s
        )
        model.fit(X_train[fit_idx], y_train[fit_idx])

        p_calib = model.predict_proba(X_train[calib_idx])[:, 1]
        scores = np.where(y_train[calib_idx] == 1, 1.0 - p_calib, p_calib)
        q = conformal_quantile(scores, alpha=alpha)

        p_test = model.predict_proba(X_test)[:, 1]
        in_1 = (1.0 - p_test) <= q
        in_0 = p_test <= q
        covered = np.where(y_test == 1, in_1, in_0)
        set_size = in_1.astype(int) + in_0.astype(int)

        covs.append(float(covered.mean()))
        sizes.append(float(set_size.mean()))
        cov_pos.append(float(covered[pos_test].mean()) if pos_test.sum() else np.nan)
        cov_neg.append(float(covered[neg_test].mean()) if neg_test.sum() else np.nan)

    def _m(x):
        a = np.asarray(x, dtype=float)
        return float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0

    cov_m, cov_s = _m(covs)
    size_m, size_s = _m(sizes)
    pos_m, pos_s = _m(cov_pos)
    neg_m, neg_s = _m(cov_neg)

    return {
        "n_rows": len(data),
        "n_train": len(train),
        "n_test": len(test),
        "n_pos_test": int(pos_test.sum()),
        "n_neg_test": int(neg_test.sum()),
        "n_scaffold_overlap": overlap,
        "coverage_mean": cov_m,
        "coverage_std": cov_s,
        "avg_set_size_mean": size_m,
        "avg_set_size_std": size_s,
        "coverage_pos_mean": pos_m,
        "coverage_pos_std": pos_s,
        "coverage_neg_mean": neg_m,
        "coverage_neg_std": neg_s,
    }


def run_grid(n_seeds: int = 20) -> pd.DataFrame:
    from curationverse.data import load_bbbp

    base = load_bbbp()
    rows = []
    for name, fn in VARIANTS.items():
        data = fn(base)
        res = evaluate_variant(data, n_seeds=n_seeds)
        res["variant"] = name
        rows.append(res)
        print(
            f"{name:16s} n={res['n_rows']:4d} test={res['n_test']:3d} "
            f"cov={res['coverage_mean']:.3f}+-{res['coverage_std']:.3f} "
            f"size={res['avg_set_size_mean']:.3f}+-{res['avg_set_size_std']:.3f} "
            f"pos={res['coverage_pos_mean']:.3f}+-{res['coverage_pos_std']:.3f} "
            f"neg={res['coverage_neg_mean']:.3f}+-{res['coverage_neg_std']:.3f} "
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
    path = out_dir / "bbbp_multiverse.parquet"
    results.to_parquet(path, index=False)
    print(f"\nSaved {path}")
