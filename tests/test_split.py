"""Tests for scaffold split and conformal helpers."""

import numpy as np
import pandas as pd

from curationverse.conformal import conformal_quantile, evaluate_coverage
from curationverse.split import scaffold_overlap, scaffold_split


def test_scaffold_split_has_no_overlap():
    rng = np.random.RandomState(0)
    pieces = ["c1ccccc1", "c1ccncc1", "C1CCCCC1", "c1ccc2ccccc2c1", "CCO", "CCN"]
    smiles = [pieces[i % len(pieces)] + "C" * int(rng.randint(0, 3)) for i in range(60)]
    df = pd.DataFrame({"smiles": smiles, "target": np.arange(60, dtype=float)})
    train, test = scaffold_split(df, test_size=0.2)
    assert scaffold_overlap(train, test) == 0
    assert len(train) + len(test) == len(df)


def test_conformal_quantile_within_range():
    res = np.linspace(0, 1, 100)
    q = conformal_quantile(res, alpha=0.1)
    assert 0.8 <= q <= 1.0


def test_evaluate_coverage_all_covered():
    y = np.array([1.0, 2.0, 3.0])
    lower = np.array([0.0, 1.0, 2.0])
    upper = np.array([2.0, 3.0, 4.0])
    assert evaluate_coverage(y, lower, upper) == 1.0


def test_evaluate_coverage_none_covered():
    y = np.array([10.0, 20.0])
    lower = np.array([0.0, 0.0])
    upper = np.array([1.0, 1.0])
    assert evaluate_coverage(y, lower, upper) == 0.0
