"""Repeated random splits (10 splits x 10 seeds) with pooled hierarchical bootstrap."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from curationverse.conformal import conformal_quantile
from curationverse.features import ecfp4_matrix
from curationverse.stable import stable_key


def sort_stable(df):
    return (
        df.assign(_k=[stable_key(s) for s in df["smiles"]])
        .sort_values(["_k", "target", "smiles"], kind="mergesort")
        .drop(columns="_k")
        .reset_index(drop=True)
    )


def hier_boot_3d(mat, n_boot=1000, seed=0):
    rng = np.random.RandomState(seed)
    ns, nse, nm = mat.shape
    out = np.empty(n_boot)
    for b in range(n_boot):
        s_idx = rng.randint(0, ns, size=ns)
        se_idx = rng.randint(0, nse, size=nse)
        m_idx = rng.randint(0, nm, size=nm)
        out[b] = mat[np.ix_(s_idx, se_idx, m_idx)].mean()
    return float(mat.mean()), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def run_esol(n_splits=10, n_seeds=10, alpha=0.1, calib_frac=0.2, test_size=0.2):
    from curationverse.data import load_esol
    df = sort_stable(load_esol())
    X = ecfp4_matrix(df["smiles"])
    y = df["target"].to_numpy()
    per_split = []
    for split_seed in range(n_splits):
        rng = np.random.RandomState(split_seed)
        perm = rng.permutation(len(df))
        n_test = int(round(test_size * len(df)))
        test_idx = perm[:n_test]
        train_idx = perm[n_test:]
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_te, y_te = X[test_idx], y[test_idx]
        covs = []
        for s in range(n_seeds):
            rs = np.random.RandomState(s + split_seed * 1000)
            p = rs.permutation(len(X_tr))
            n_cal = max(1, int(round(calib_frac * len(X_tr))))
            cal_idx, fit_idx = p[:n_cal], p[n_cal:]
            model = RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=s)
            model.fit(X_tr[fit_idx], y_tr[fit_idx])
            res = np.abs(y_tr[cal_idx] - model.predict(X_tr[cal_idx]))
            q = conformal_quantile(res, alpha=alpha)
            preds = model.predict(X_te)
            covs.append((y_te >= preds - q) & (y_te <= preds + q))
        per_split.append(np.vstack(covs))
    mat = np.stack(per_split, axis=0).astype(float)
    mean, lo, hi = hier_boot_3d(mat)
    print(f"ESOL random ({n_splits} splits x {n_seeds} seeds): {mean:.3f} [{lo:.3f}, {hi:.3f}]  n_mol={mat.shape[2]}")
    return {"dataset": "ESOL", "metric": "coverage", "mean": mean, "ci_lo": lo, "ci_hi": hi,
            "n_test": mat.shape[2], "n_splits": n_splits, "n_seeds": n_seeds}


def run_bbbp(n_splits=10, n_seeds=10, alpha=0.1, calib_frac=0.2, test_size=0.2):
    from curationverse.data import load_bbbp
    df = sort_stable(load_bbbp())
    X = ecfp4_matrix(df["smiles"])
    y = df["target"].astype(int).to_numpy()
    per_split = {"marginal": [], "positive": [], "negative": []}
    for split_seed in range(n_splits):
        rng = np.random.RandomState(split_seed)
        perm = rng.permutation(len(df))
        n_test = int(round(test_size * len(df)))
        test_idx = perm[:n_test]
        train_idx = perm[n_test:]
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_te, y_te = X[test_idx], y[test_idx]
        pos_mask = y_te == 1
        neg_mask = y_te == 0
        marg, pos, neg = [], [], []
        for s in range(n_seeds):
            rs = np.random.RandomState(s + split_seed * 1000)
            p = rs.permutation(len(X_tr))
            n_cal = max(1, int(round(calib_frac * len(X_tr))))
            cal_idx, fit_idx = p[:n_cal], p[n_cal:]
            model = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=s)
            model.fit(X_tr[fit_idx], y_tr[fit_idx])
            p_cal = model.predict_proba(X_tr[cal_idx])[:, 1]
            scores = np.where(y_tr[cal_idx] == 1, 1.0 - p_cal, p_cal)
            q = conformal_quantile(scores, alpha=alpha)
            p_te = model.predict_proba(X_te)[:, 1]
            in_1 = (1.0 - p_te) <= q
            in_0 = p_te <= q
            covered = np.where(y_te == 1, in_1, in_0)
            marg.append(covered.mean())
            pos.append(covered[pos_mask].mean())
            neg.append(covered[neg_mask].mean())
        per_split["marginal"].append(np.array(marg))
        per_split["positive"].append(np.array(pos))
        per_split["negative"].append(np.array(neg))
    rows = []
    for metric in ["marginal", "positive", "negative"]:
        arr = np.array(per_split[metric])
        rng = np.random.RandomState(0)
        n_boot = 1000
        boot = np.empty(n_boot)
        for b in range(n_boot):
            si = rng.randint(0, arr.shape[0], size=arr.shape[0])
            sei = rng.randint(0, arr.shape[1], size=arr.shape[1])
            boot[b] = arr[np.ix_(si, sei)].mean()
        mean = float(arr.mean())
        lo, hi = np.percentile(boot, [2.5, 97.5])
        print(f"BBBP random {metric} ({n_splits}x{n_seeds}): {mean:.3f} [{lo:.3f}, {hi:.3f}]")
        rows.append({"dataset": "BBBP", "metric": metric, "mean": mean, "ci_lo": lo, "ci_hi": hi,
                     "n_splits": n_splits, "n_seeds": n_seeds})
    return rows


if __name__ == "__main__":
    rows = [run_esol()]
    rows.extend(run_bbbp())
    pd.DataFrame(rows).to_parquet("experiments/results/random_split_repeated.parquet", index=False)
    print("Saved experiments/results/random_split_repeated.parquet")
