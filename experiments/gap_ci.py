"""Hierarchical bootstrap CIs for the positive-minus-negative coverage gap (BBBP)."""

import pickle
import numpy as np
import pandas as pd


def boot_gap(pos_mat, neg_mat, n_boot=1000, seed=0):
    rng = np.random.RandomState(seed)
    ns_p, n_p = pos_mat.shape
    ns_n, n_n = neg_mat.shape
    out = np.empty(n_boot)
    for b in range(n_boot):
        s_idx = rng.randint(0, ns_p, size=ns_p)
        ip = rng.randint(0, n_p, size=n_p)
        ineg = rng.randint(0, n_n, size=n_n)
        out[b] = pos_mat[np.ix_(s_idx, ip)].mean() - neg_mat[np.ix_(s_idx, ineg)].mean()
    obs = pos_mat.mean() - neg_mat.mean()
    lo, hi = np.percentile(out, [2.5, 97.5])
    return obs, lo, hi


def main():
    store = pickle.load(open("experiments/results/hier_store.pkl", "rb"))
    variants = ["raw", "strip", "std", "strip+std", "dedup", "std+dedup", "strip+dedup", "strip+std+dedup"]
    rows = []
    for v in variants:
        _, pos = store[("BBBP", v, "positive")]
        _, neg = store[("BBBP", v, "negative")]
        obs, lo, hi = boot_gap(pos, neg)
        ex = not (lo <= 0.0 <= hi)
        rows.append({"variant": v, "gap": obs, "ci_lo": lo, "ci_hi": hi, "excludes_zero": ex})
        print(f"{v:16s} gap={obs:.3f} [{lo:.3f}, {hi:.3f}]  excludes0={ex}")
    pd.DataFrame(rows).to_parquet("experiments/results/bbbp_gap_ci.parquet", index=False)
    print("Saved experiments/results/bbbp_gap_ci.parquet")


if __name__ == "__main__":
    main()
