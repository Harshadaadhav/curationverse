"""Hierarchical bootstrap (seeds + molecules) + paired diffs + TOST bound."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from curationverse.conformal import conformal_quantile
from curationverse.curate import deduplicate, standardize, strip_salts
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


def _run_reg(df, n_seeds, alpha, test_size, calib_frac):
    data = sort_stable(df)
    train, test = scaffold_split(data, test_size=test_size)
    X_tr = ecfp4_matrix(train["smiles"]); y_tr = train["target"].to_numpy()
    X_te = ecfp4_matrix(test["smiles"]); y_te = test["target"].to_numpy()
    keys_te = np.array([stable_key(s) for s in test["smiles"]])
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
    return keys_te, np.vstack(covs).astype(float)


def _run_clf(df, n_seeds, alpha, test_size, calib_frac):
    data = sort_stable(df)
    train, test = scaffold_split(data, test_size=test_size)
    X_tr = ecfp4_matrix(train["smiles"]); y_tr = train["target"].astype(int).to_numpy()
    X_te = ecfp4_matrix(test["smiles"]); y_te = test["target"].astype(int).to_numpy()
    keys_te = np.array([stable_key(s) for s in test["smiles"]])
    pos_mask = y_te == 1
    neg_mask = y_te == 0
    marg, pos, neg = [], [], []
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
        pos.append(covered[pos_mask])
        neg.append(covered[neg_mask])
    keys_pos = keys_te[pos_mask]
    keys_neg = keys_te[neg_mask]
    return keys_te, np.vstack(marg).astype(float), np.vstack(pos).astype(float), np.vstack(neg).astype(float), keys_pos, keys_neg


def hier_boot(mat, n_boot=1000, seed=0):
    rng = np.random.RandomState(seed)
    n_seeds, n_test = mat.shape
    out = np.empty(n_boot)
    for b in range(n_boot):
        s_idx = rng.randint(0, n_seeds, size=n_seeds)
        m_idx = rng.randint(0, n_test, size=n_test)
        out[b] = mat[np.ix_(s_idx, m_idx)].mean()
    return float(mat.mean()), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def _align_shared(keys_a, mat_a, keys_b, mat_b):
    if len(keys_a) == len(keys_b) and all(x == y for x, y in zip(keys_a, keys_b)):
        return mat_a, mat_b
    seen = {}
    for i, k in enumerate(keys_a):
        if k not in seen:
            seen[k] = i
    idx_a, idx_b = [], []
    used = set()
    for j, k in enumerate(keys_b):
        if k in seen and k not in used:
            used.add(k)
            idx_a.append(seen[k])
            idx_b.append(j)
    return mat_a[:, idx_a], mat_b[:, idx_b]


def hier_diff(keys_a, mat_a, keys_b, mat_b, n_boot=1000, seed=0):
    a, b = _align_shared(keys_a, mat_a, keys_b, mat_b)
    n = min(a.shape[1], b.shape[1])
    a, b = a[:, :n], b[:, :n]
    rng = np.random.RandomState(seed)
    n_seeds = a.shape[0]
    out = np.empty(n_boot)
    for i in range(n_boot):
        s_idx = rng.randint(0, n_seeds, size=n_seeds)
        m_idx = rng.randint(0, n, size=n)
        out[i] = a[np.ix_(s_idx, m_idx)].mean() - b[np.ix_(s_idx, m_idx)].mean()
    obs = a.mean() - b.mean()
    lo, hi = np.percentile(out, [2.5, 97.5])
    tst = max(abs(lo), abs(hi))
    return float(obs), float(lo), float(hi), float(tst), int(n)


def main():
    from curationverse.data import load_esol, load_bbbp

    n_seeds = 20
    alpha = 0.1
    store = {}
    rows = []

    print("=== ESOL hierarchical bootstrap ===", flush=True)
    base = load_esol()
    for name, fn in VARIANTS_REG.items():
        keys, mat = _run_reg(fn(base), n_seeds, alpha, 0.2, 0.2)
        store[("ESOL", name)] = (keys, mat)
        m, lo, hi = hier_boot(mat)
        rows.append({"dataset": "ESOL", "variant": name, "metric": "coverage",
                     "mean": m, "ci_lo": lo, "ci_hi": hi, "n_test": mat.shape[1]})
        print(f"  {name:16s} {m:.3f} [{lo:.3f}, {hi:.3f}]  n_test={mat.shape[1]}", flush=True)

    print("\n=== BBBP hierarchical bootstrap ===", flush=True)
    base = load_bbbp()
    for name, fn in VARIANTS_CLF.items():
        keys, marg, pos, neg, keys_pos, keys_neg = _run_clf(fn(base), n_seeds, alpha, 0.2, 0.2)
        store[("BBBP", name, "marginal")] = (keys, marg)
        store[("BBBP", name, "positive")] = (keys_pos, pos)
        store[("BBBP", name, "negative")] = (keys_neg, neg)
        mm, ml, mh = hier_boot(marg)
        pm, pl, ph = hier_boot(pos)
        nm, nl, nh = hier_boot(neg)
        rows.append({"dataset": "BBBP", "variant": name, "metric": "marginal",
                     "mean": mm, "ci_lo": ml, "ci_hi": mh, "n_test": marg.shape[1]})
        rows.append({"dataset": "BBBP", "variant": name, "metric": "positive",
                     "mean": pm, "ci_lo": pl, "ci_hi": ph, "n_test": pos.shape[1]})
        rows.append({"dataset": "BBBP", "variant": name, "metric": "negative",
                     "mean": nm, "ci_lo": nl, "ci_hi": nh, "n_test": neg.shape[1]})
        print(f"  {name:16s} marg={mm:.3f} [{ml:.3f},{mh:.3f}]  pos={pm:.3f}  "
              f"neg={nm:.3f} [{nl:.3f},{nh:.3f}]  n_neg={neg.shape[1]}", flush=True)

    import pickle
    with open("experiments/results/hier_store.pkl", "wb") as f:
        pickle.dump(store, f)
    print("\n=== Paired hierarchical difference CIs (with TOST bound) ===", flush=True)
    diffs = []
    pairs = [
        (("ESOL", "raw"), ("ESOL", "strip")),
        (("ESOL", "raw"), ("ESOL", "std")),
        (("BBBP", "raw", "negative"), ("BBBP", "strip", "negative")),
        (("BBBP", "raw", "negative"), ("BBBP", "std", "negative")),
        (("BBBP", "std", "negative"), ("BBBP", "std+dedup", "negative")),
        (("BBBP", "strip", "negative"), ("BBBP", "strip+dedup", "negative")),
    ]
    for ka, kb in pairs:
        keys_a, mat_a = store[ka]
        keys_b, mat_b = store[kb]
        obs, lo, hi, tst, n_pair = hier_diff(keys_a, mat_a, keys_b, mat_b)
        sig = not (lo <= 0.0 <= hi)
        label = "/".join(ka) + " - " + "/".join(kb)
        print(f"  {label}: {obs:+.3f} [{lo:+.3f}, {hi:+.3f}]  "
              f"equiv-margin<= {tst:.3f}  n_paired={n_pair}  {'SIGNIFICANT' if sig else 'not significant'}", flush=True)
        diffs.append({"a": "/".join(ka), "b": "/".join(kb), "diff": obs,
                      "ci_lo": lo, "ci_hi": hi, "tost_bound": tst, "n_paired": n_pair, "significant": sig})

    pd.DataFrame(rows).to_parquet("experiments/results/bootstrap_hier_cis.parquet", index=False)
    pd.DataFrame(diffs).to_parquet("experiments/results/bootstrap_hier_diffs.parquet", index=False)
    print("\nSaved experiments/results/bootstrap_hier_cis.parquet")
    print("Saved experiments/results/bootstrap_hier_diffs.parquet")


if __name__ == "__main__":
    main()
