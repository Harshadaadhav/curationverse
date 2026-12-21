"""Bootstrap confidence intervals on test-set coverage and variant differences."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from curationverse.conformal import conformal_quantile
from curationverse.curate import deduplicate, standardize, strip_salts
from curationverse.features import ecfp4_matrix
from curationverse.split import scaffold_split
from curationverse.stable import stable_key

VARIANTS_REG = {
    "raw": lambda df: df,
    "strip": lambda df: strip_salts(df),
    "std": lambda df: standardize(df),
    "strip+std": lambda df: standardize(strip_salts(df)),
    "dedup": lambda df: deduplicate(df),
    "std+dedup": lambda df: deduplicate(standardize(df)),
    "strip+dedup": lambda df: deduplicate(strip_salts(df)),
    "strip+std+dedup": lambda df: deduplicate(standardize(strip_salts(df))),
}

VARIANTS_CLF = {
    "raw": lambda df: df,
    "strip": lambda df: strip_salts(df),
    "std": lambda df: standardize(df),
    "strip+std": lambda df: standardize(strip_salts(df)),
    "dedup": lambda df: deduplicate(df, task="classification"),
    "std+dedup": lambda df: deduplicate(standardize(df), task="classification"),
    "strip+dedup": lambda df: deduplicate(strip_salts(df), task="classification"),
    "strip+std+dedup": lambda df: deduplicate(standardize(strip_salts(df)), task="classification"),
}


def _sort(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.assign(_k=[stable_key(s) for s in df["smiles"]])
        .sort_values(["_k", "target", "smiles"], kind="mergesort")
        .drop(columns="_k")
        .reset_index(drop=True)
    )


def per_seed_cov_reg(df, n_seeds=20, alpha=0.1, test_size=0.2, calib_frac=0.2):
    data = _sort(df)
    train, test = scaffold_split(data, test_size=test_size)
    X_train = ecfp4_matrix(train["smiles"])
    y_train = train["target"].to_numpy()
    X_test = ecfp4_matrix(test["smiles"])
    y_test = test["target"].to_numpy()

    covs = []
    for s in range(n_seeds):
        rng = np.random.RandomState(s)
        perm = rng.permutation(len(train))
        n_calib = max(1, int(round(calib_frac * len(train))))
        calib_idx, fit_idx = perm[:n_calib], perm[n_calib:]
        model = RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=s)
        model.fit(X_train[fit_idx], y_train[fit_idx])
        calib_res = np.abs(y_train[calib_idx] - model.predict(X_train[calib_idx]))
        q = conformal_quantile(calib_res, alpha=alpha)
        preds = model.predict(X_test)
        covered = (y_test >= preds - q) & (y_test <= preds + q)
        covs.append(covered)
    return covs


def per_seed_cov_clf(df, n_seeds=20, alpha=0.1, test_size=0.2, calib_frac=0.2):
    data = _sort(df)
    train, test = scaffold_split(data, test_size=test_size)
    X_train = ecfp4_matrix(train["smiles"])
    y_train = train["target"].astype(int).to_numpy()
    X_test = ecfp4_matrix(test["smiles"])
    y_test = test["target"].astype(int).to_numpy()
    pos_mask = y_test == 1
    neg_mask = y_test == 0

    marg, pos, neg = [], [], []
    for s in range(n_seeds):
        rng = np.random.RandomState(s)
        perm = rng.permutation(len(train))
        n_calib = max(1, int(round(calib_frac * len(train))))
        calib_idx, fit_idx = perm[:n_calib], perm[n_calib:]
        model = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=s)
        model.fit(X_train[fit_idx], y_train[fit_idx])
        p_calib = model.predict_proba(X_train[calib_idx])[:, 1]
        scores = np.where(y_train[calib_idx] == 1, 1.0 - p_calib, p_calib)
        q = conformal_quantile(scores, alpha=alpha)
        p_test = model.predict_proba(X_test)[:, 1]
        in_1 = (1.0 - p_test) <= q
        in_0 = p_test <= q
        covered = np.where(y_test == 1, in_1, in_0)
        marg.append(covered)
        pos.append(covered[pos_mask])
        neg.append(covered[neg_mask])
    return marg, pos, neg


def boot_ci(covs, n_boot=1000, seed=0):
    rng = np.random.RandomState(seed)
    mat = np.vstack([c.astype(float) for c in covs])
    n = mat.shape[1]
    boot = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.randint(0, n, size=n)
        boot[b] = mat[:, idx].mean()
    return float(mat.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def boot_diff_ci(covs_a, covs_b, n_boot=1000, seed=0):
    """Bootstrap CI for mean(a) - mean(b), independent resampling."""
    rng = np.random.RandomState(seed)
    ma = np.vstack([c.astype(float) for c in covs_a])
    mb = np.vstack([c.astype(float) for c in covs_b])
    na, nb = ma.shape[1], mb.shape[1]
    boot = np.empty(n_boot)
    for b in range(n_boot):
        ia = rng.randint(0, na, size=na)
        ib = rng.randint(0, nb, size=nb)
        boot[b] = ma[:, ia].mean() - mb[:, ib].mean()
    obs = ma.mean() - mb.mean()
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(obs), float(lo), float(hi)


def main() -> None:
    from curationverse.data import load_esol, load_bbbp

    Path("experiments/results").mkdir(parents=True, exist_ok=True)
    rows = []
    store = {}

    print("=== ESOL ===")
    base = load_esol()
    for name, fn in VARIANTS_REG.items():
        covs = per_seed_cov_reg(fn(base))
        store[("ESOL", name)] = covs
        mean, lo, hi = boot_ci(covs)
        n_test = covs[0].shape[0]
        rows.append({"dataset": "ESOL", "variant": name, "metric": "coverage",
                     "mean": mean, "ci_lo": lo, "ci_hi": hi, "n_test": n_test})
        print(f"  {name:16s} {mean:.3f} [{lo:.3f}, {hi:.3f}]  n_test={n_test}")

    print("\n=== BBBP ===")
    base = load_bbbp()
    for name, fn in VARIANTS_CLF.items():
        marg, pos, neg = per_seed_cov_clf(fn(base))
        store[("BBBP", name, "marginal")] = marg
        store[("BBBP", name, "positive")] = pos
        store[("BBBP", name, "negative")] = neg
        for metric, covs in [("marginal", marg), ("positive", pos), ("negative", neg)]:
            mean, lo, hi = boot_ci(covs)
            n = covs[0].shape[0]
            rows.append({"dataset": "BBBP", "variant": name, "metric": metric,
                         "mean": mean, "ci_lo": lo, "ci_hi": hi, "n_test": n})
        m = boot_ci(marg)[0]
        p = boot_ci(pos)[0]
        nn = boot_ci(neg)
        gap_obs, gap_lo, gap_hi = boot_diff_ci(pos, neg)
        gap_sig = not (gap_lo <= 0.0 <= gap_hi)
        print(f"  {name:16s} marg={m:.3f}  pos={p:.3f}  neg={nn[0]:.3f} [{nn[1]:.3f},{nn[2]:.3f}]  "
              f"n_neg={neg[0].shape[0]}  pos-neg={gap_obs:+.3f} [{gap_lo:+.3f},{gap_hi:+.3f}]  "
              f"{'SIGNIFICANT' if gap_sig else 'not significant'}")
        # also save the gap for the parquet
        rows.append({"dataset": "BBBP", "variant": name, "metric": "pos_minus_neg",
                     "mean": gap_obs, "ci_lo": gap_lo, "ci_hi": gap_hi,
                     "n_test": pos[0].shape[0] + neg[0].shape[0]})

    print("\n=== Key difference CIs ===")
    diffs = []
    comparisons = [
        (("ESOL", "raw"), ("ESOL", "strip")),
        (("ESOL", "raw"), ("ESOL", "std")),
        (("BBBP", "raw", "negative"), ("BBBP", "strip", "negative")),
        (("BBBP", "raw", "negative"), ("BBBP", "std", "negative")),
        (("BBBP", "std", "negative"), ("BBBP", "std+dedup", "negative")),
        (("BBBP", "strip", "negative"), ("BBBP", "strip+dedup", "negative")),
    ]
    for key_a, key_b in comparisons:
        obs, lo, hi = boot_diff_ci(store[key_a], store[key_b])
        significant = not (lo <= 0.0 <= hi)
        label_a = "/".join(key_a)
        label_b = "/".join(key_b)
        print(f"  {label_a} - {label_b}: {obs:+.3f} [{lo:+.3f}, {hi:+.3f}]  "
              f"{'SIGNIFICANT' if significant else 'not significant'}")
        diffs.append({"a": label_a, "b": label_b, "diff": obs,
                      "ci_lo": lo, "ci_hi": hi, "significant": significant})

    pd.DataFrame(rows).to_parquet("experiments/results/bootstrap_cis.parquet", index=False)
    pd.DataFrame(diffs).to_parquet("experiments/results/bootstrap_diffs.parquet", index=False)
    print("\nSaved experiments/results/bootstrap_cis.parquet")
    print("Saved experiments/results/bootstrap_diffs.parquet")


if __name__ == "__main__":
    main()
