"""Control: same model + conformal procedure on a random 80/20 split."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from curationverse.conformal import conformal_quantile
from curationverse.features import ecfp4_matrix
from curationverse.stable import stable_key


def random_split(df, test_size=0.2, seed=0):
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(df))
    n_test = int(round(test_size * len(df)))
    test_idx = perm[:n_test]
    train_idx = perm[n_test:]
    train = df.iloc[sorted(train_idx)].reset_index(drop=True)
    test = df.iloc[sorted(test_idx)].reset_index(drop=True)
    return train, test


def sort_stable(df):
    return (
        df.assign(_k=[stable_key(s) for s in df["smiles"]])
        .sort_values(["_k", "target", "smiles"], kind="mergesort")
        .drop(columns="_k")
        .reset_index(drop=True)
    )


def boot_ci(covs, n_boot=1000, seed=0):
    rng = np.random.RandomState(seed)
    mat = np.vstack([c.astype(float) for c in covs])
    n = mat.shape[1]
    boot = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.randint(0, n, size=n)
        boot[b] = mat[:, idx].mean()
    return float(mat.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def esol_control(n_seeds=20, alpha=0.1, calib_frac=0.2):
    from curationverse.data import load_esol
    df = sort_stable(load_esol())
    train, test = random_split(df, test_size=0.2, seed=0)
    X_tr = ecfp4_matrix(train["smiles"]); y_tr = train["target"].to_numpy()
    X_te = ecfp4_matrix(test["smiles"]); y_te = test["target"].to_numpy()
    covs = []
    for s in range(n_seeds):
        rng = np.random.RandomState(s)
        perm = rng.permutation(len(train))
        n_cal = max(1, int(round(calib_frac * len(train))))
        cal_idx, fit_idx = perm[:n_cal], perm[n_cal:]
        model = RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=s)
        model.fit(X_tr[fit_idx], y_tr[fit_idx])
        res = np.abs(y_tr[cal_idx] - model.predict(X_tr[cal_idx]))
        q = conformal_quantile(res, alpha=alpha)
        preds = model.predict(X_te)
        covs.append((y_te >= preds - q) & (y_te <= preds + q))
    mean, lo, hi = boot_ci(covs)
    n = covs[0].shape[0]
    print(f"ESOL random split: coverage {mean:.3f} [{lo:.3f}, {hi:.3f}]  n_test={n}", flush=True)
    return {"dataset": "ESOL", "metric": "coverage", "mean": mean, "ci_lo": lo, "ci_hi": hi, "n_test": n}


def bbbp_control(n_seeds=20, alpha=0.1, calib_frac=0.2):
    from curationverse.data import load_bbbp
    df = sort_stable(load_bbbp())
    train, test = random_split(df, test_size=0.2, seed=0)
    X_tr = ecfp4_matrix(train["smiles"]); y_tr = train["target"].astype(int).to_numpy()
    X_te = ecfp4_matrix(test["smiles"]); y_te = test["target"].astype(int).to_numpy()
    pos = y_te == 1; neg = y_te == 0
    marg, poss, negs, sizes = [], [], [], []
    for s in range(n_seeds):
        rng = np.random.RandomState(s)
        perm = rng.permutation(len(train))
        n_cal = max(1, int(round(calib_frac * len(train))))
        cal_idx, fit_idx = perm[:n_cal], perm[n_cal:]
        model = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=s)
        model.fit(X_tr[fit_idx], y_tr[fit_idx])
        p_cal = model.predict_proba(X_tr[cal_idx])[:, 1]
        scores = np.where(y_tr[cal_idx] == 1, 1.0 - p_cal, p_cal)
        q = conformal_quantile(scores, alpha=alpha)
        p_te = model.predict_proba(X_te)[:, 1]
        in_1 = (1.0 - p_te) <= q
        in_0 = p_te <= q
        covered = np.where(y_te == 1, in_1, in_0)
        marg.append(covered)
        poss.append(covered[pos])
        negs.append(covered[neg])
        sizes.append(in_1.astype(int) + in_0.astype(int))
    mm, ml, mh = boot_ci(marg)
    pm, pl, ph = boot_ci(poss)
    nm, nl, nh = boot_ci(negs)
    print(f"BBBP random split: marginal {mm:.3f} [{ml:.3f}, {mh:.3f}]  "
          f"pos {pm:.3f}  neg {nm:.3f} [{nl:.3f}, {nh:.3f}]  "
          f"n_neg={negs[0].shape[0]}  size={np.mean([x.mean() for x in sizes]):.3f}", flush=True)
    rows = [
        {"dataset": "BBBP", "metric": "marginal", "mean": mm, "ci_lo": ml, "ci_hi": mh, "n_test": marg[0].shape[0]},
        {"dataset": "BBBP", "metric": "positive", "mean": pm, "ci_lo": pl, "ci_hi": ph, "n_test": poss[0].shape[0]},
        {"dataset": "BBBP", "metric": "negative", "mean": nm, "ci_lo": nl, "ci_hi": nh, "n_test": negs[0].shape[0]},
    ]
    return rows


if __name__ == "__main__":
    rows = [esol_control()]
    rows.extend(bbbp_control())
    pd.DataFrame(rows).to_parquet("experiments/results/random_split_baseline.parquet", index=False)
    print("Saved experiments/results/random_split_baseline.parquet")
