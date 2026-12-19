"""Smoke test for the audit CLI."""

from pathlib import Path

import pandas as pd

from curationverse.cli import audit


def test_audit_runs_on_tiny_csv(tmp_path: Path):
    csv_path = tmp_path / "tiny.csv"
    pd.DataFrame(
        {
            "smiles": ["CCO", "c1ccccc1", "CCC", "c1ccncc1", "CCN"] * 4,
            "target": [0.0, 1.0, 2.0, 3.0, 4.0] * 4,
        }
    ).to_csv(csv_path, index=False)

    results = audit(
        csv_path=str(csv_path),
        smiles_col="smiles",
        target_col="target",
        task="regression",
        alpha=0.1,
        n_seeds=2,
        test_size=0.2,
        calib_frac=0.2,
    )
    assert set(results["variant"]) == {"raw", "strip", "std", "std+dedup"}
    assert (results["coverage_mean"] >= 0).all()
    assert (results["coverage_mean"] <= 1).all()
