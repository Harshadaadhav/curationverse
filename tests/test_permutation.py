"""Permutation invariance: shuffling input rows must not change results."""

import numpy as np

from curationverse.data import load_bbbp, load_esol
from curationverse.multiverse import evaluate_variant as eval_reg
from curationverse.multiverse_classification import evaluate_variant as eval_clf


def test_esol_row_order_invariance():
    df = load_esol()
    base = eval_reg(df, n_seeds=2)
    rng = np.random.RandomState(0)
    for _ in range(2):
        perm = rng.permutation(len(df))
        shuffled = df.iloc[perm].reset_index(drop=True)
        res = eval_reg(shuffled, n_seeds=2)
        assert abs(res["coverage_mean"] - base["coverage_mean"]) < 1e-9


def test_bbbp_row_order_invariance():
    df = load_bbbp()
    base = eval_clf(df, n_seeds=2)
    rng = np.random.RandomState(0)
    for _ in range(2):
        perm = rng.permutation(len(df))
        shuffled = df.iloc[perm].reset_index(drop=True)
        res = eval_clf(shuffled, n_seeds=2)
        assert abs(res["coverage_mean"] - base["coverage_mean"]) < 1e-9
