"""Mondrian (class-conditional) conformal on BBBP: scaffold vs random split."""

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from curationverse.conformal import conformal_quantile
from curationverse.features import ecfp4_matrix
from curationverse.split import scaffold_split
from curationverse.stable import stable_key


def sort_stable(df):
    return (
        df.assign(_k=[stable_key(s) for s in df["smiles"]])
        .sort_values(["_k", "target", "smiles"], kind="mergesort")
        .drop(columns="_k")
        .reset_index(drop=True)
    )


def random_split(df, test_size=0.2, seed=0):
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(df))
    n_test = int(round(test_size * len(df)))
    test_idx = perm[:n_test]
    train_idx = perm[n_test:]
    train = df.iloc[sorted(train_idx)].reset_index(drop=True)
    test = df.iloc[sorted(test_idx)].reset_index(drop=True)
    return train, test


def hier_boot(mat, n_boot=1000, seed=0):
    rng = np.random.RandomState(seed)
    ns, nm = mat.shape
    out = np.empty(n_boot)
    for b in range(n_boot):
        si = rng.randint(0, ns, size=ns)
        mi = rng.randint(0, nm, size=nm)
        out[b] = mat[np.ix_(si, mi)].mean()
    return float(mat.mean()), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def mondrian_eval(df, split_fn, n_seeds=20, alpha=0.1, calib_frac=0.2):
    train, test = split_fn(df)
    X_tr = ecfp4_matrix(train["smiles"])
    y_tr = train["target"].astype(int).to_numpy()
    X_te = ecfp4_matrix(test["smiles"])
    y_te = test["target"].astype(int).to_numpy()
    pos_te = y_te == 1
    neg_te = y_te == 0
    marg, pos, neg, size = [], [], [], []
    for s in range(n_seeds):
        rng = np.random.RandomState(s)
        perm = rng.permutation(len(train))
        n_cal = max(1, int(round(calib_frac * len(train))))
        cal_idx, fit_idx = perm[:n_cal], perm[n_cal:]
        model = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=s)
        model.fit(X_tr[fit_idx], y_tr[fit_idx])
        p_cal = model.predict_proba(X_tr[cal_idx])[:, 1]
        y_cal = y_tr[cal_idx]
        cal_0 = p_cal[y_cal == 0]
        cal_1 = p_cal[y_cal == 1]
        scores_0 = cal_0
        scores_1 = 1.0 - cal_1
        q_0 = conformal_quantile(scores_0, alpha=alpha)
        q_1 = conformal_quantile(scores_1, alpha=alpha)
        p_te = model.predict_proba(X_te)[:, 1]
        in_0 = p_te <= q_0
        in_1 = (1.0 - p_te) <= q_1
        covered = np.where(y_te == 1, in_1, in_0)
        size_arr = in_0.astype(int) + in_1.astype(int)
        marg.append(covered)
        pos.append(covered[pos_te])
        neg.append(covered[neg_te])
        size.append(size_arr)
    return {
        "marginal": np.vstack(marg).astype(float),
        "positive": np.vstack(pos).astype(float),
        "negative": np.vstack(neg).astype(float),
        "size": np.vstack(size).astype(float),
    }


def main():
    from curationverse.data import load_bbbp
    df = sort_stable(load_bbbp())

    print("=== BBBP Mondrian (scaffold split) ===")
    scaf = mondrian_eval(df, lambda d: scaffold_split(d, test_size=0.2))
    for k in ["marginal", "positive", "negative", "size"]:
        m, lo, hi = hier_boot(scaf[k])
        print(f"  {k:10s} {m:.3f} [{lo:.3f}, {hi:.3f}]  n={scaf[k].shape[1]}")

    print("=== BBBP Mondrian (random split) ===")
    rand = mondrian_eval(df, lambda d: random_split(d, test_size=0.2, seed=0))
    for k in ["marginal", "positive", "negative", "size"]:
        m, lo, hi = hier_boot(rand[k])
        print(f"  {k:10s} {m:.3f} [{lo:.3f}, {hi:.3f}]  n={rand[k].shape[1]}")


if __name__ == "__main__":
    main()
