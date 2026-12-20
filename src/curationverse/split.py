"""Scaffold-based train/test splitting for curationverse."""

from __future__ import annotations

import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold


def get_scaffold(smiles: str) -> str:
    """Return Bemis-Murcko scaffold SMILES, or the molecule itself if acyclic."""
    if not isinstance(smiles, str):
        return ""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return smiles
    canon = Chem.MolToSmiles(mol, canonical=True)
    mol = Chem.MolFromSmiles(canon)
    if mol is None:
        return canon
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    if scaffold is None or scaffold.GetNumAtoms() == 0:
        return canon
    return Chem.MolToSmiles(scaffold, canonical=True)


def scaffold_split(
    df: pd.DataFrame,
    smiles_col: str = "smiles",
    test_size: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Greedy scaffold split: largest scaffold groups go to train first.

    Returns (train_df, test_df), each with a ``scaffold`` column.
    Deterministic and guarantees zero scaffold overlap.
    """
    df = df.copy()
    df["scaffold"] = df[smiles_col].apply(get_scaffold)

    groups = df.groupby("scaffold").indices
    sorted_groups = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))

    n_total = len(df)
    n_train_target = int(round(n_total * (1.0 - test_size)))

    train_idx: list[int] = []
    test_idx: list[int] = []

    for _scaffold, idx_arr in sorted_groups:
        if len(train_idx) + len(idx_arr) <= n_train_target:
            train_idx.extend(idx_arr.tolist())
        else:
            test_idx.extend(idx_arr.tolist())

    train_df = df.iloc[sorted(train_idx)].reset_index(drop=True)
    test_df = df.iloc[sorted(test_idx)].reset_index(drop=True)
    return train_df, test_df


def scaffold_overlap(train_df: pd.DataFrame, test_df: pd.DataFrame) -> int:
    """Number of scaffolds shared between train and test."""
    return len(set(train_df["scaffold"]) & set(test_df["scaffold"]))
