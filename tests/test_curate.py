"""Tests for curation functions."""

import pandas as pd

from curationverse.curate import deduplicate, standardize, strip_salts


def test_strip_salts_removes_sodium_counterion():
    df = pd.DataFrame({"smiles": ["CC(=O)Oc1ccccc1C(=O)[O-].[Na+]"]})
    out = strip_salts(df)
    assert len(out) == 1
    assert "." not in out.loc[0, "smiles"]


def test_strip_salts_drops_invalid_smiles():
    df = pd.DataFrame({"smiles": ["not_a_smiles", "CCO"]})
    out = strip_salts(df)
    assert len(out) == 1
    assert out.loc[0, "smiles"] == "CCO"


def test_standardize_returns_canonical():
    df = pd.DataFrame({"smiles": ["C(C)O", "OCC"]})
    out = standardize(df)
    assert out["smiles"].nunique() == 1


def test_deduplicate_regression_averages():
    df = pd.DataFrame({"smiles": ["CCO", "CCO", "CCC"], "target": [1.0, 3.0, 5.0]})
    out = deduplicate(df, task="regression")
    assert len(out) == 2
    assert out.loc[out["smiles"] == "CCO", "target"].iloc[0] == 2.0


def test_deduplicate_classification_majority():
    df = pd.DataFrame({"smiles": ["CCO", "CCO", "CCO"], "target": [1, 1, 0]})
    out = deduplicate(df, task="classification")
    assert len(out) == 1
    assert out.loc[0, "target"] == 1
