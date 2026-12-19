"""Data curation functions for curationverse."""

from __future__ import annotations

import pandas as pd
from rdkit import Chem
from rdkit.Chem import SaltRemover
from rdkit.Chem.MolStandardize import rdMolStandardize


def strip_salts(df: pd.DataFrame, smiles_col: str = "smiles") -> pd.DataFrame:
    """Remove salt fragments, keeping the largest organic fragment."""
    remover = SaltRemover.SaltRemover()
    result = df.copy()

    def _strip(smi: object) -> str | None:
        if not isinstance(smi, str) or not smi.strip():
            return None
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None
        stripped = remover.StripMol(mol)
        if stripped is None or stripped.GetNumAtoms() == 0:
            return None
        return Chem.MolToSmiles(stripped)

    result[smiles_col] = result[smiles_col].apply(_strip)
    result = result.dropna(subset=[smiles_col]).reset_index(drop=True)
    return result


def standardize(df: pd.DataFrame, smiles_col: str = "smiles") -> pd.DataFrame:
    """Apply RDKit chemical standardization and canonical SMILES."""
    result = df.copy()
    normalizer = rdMolStandardize.Normalizer()

    def _std(smi: object) -> str | None:
        if not isinstance(smi, str) or not smi.strip():
            return None
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None
        mol = normalizer.normalize(mol)
        if mol is None:
            return None
        return Chem.MolToSmiles(mol, canonical=True)

    result[smiles_col] = result[smiles_col].apply(_std)
    result = result.dropna(subset=[smiles_col]).reset_index(drop=True)
    return result


def deduplicate(
    df: pd.DataFrame,
    smiles_col: str = "smiles",
    target_col: str = "target",
    task: str = "regression",
) -> pd.DataFrame:
    """Drop duplicate SMILES.

    task='regression'  -> average target
    task='classification' -> majority vote (mode of int labels)
    """
    if task == "classification":
        return (
            df.groupby(smiles_col, as_index=False)[target_col]
            .agg(lambda s: int(s.mode().iloc[0]))
            .reset_index(drop=True)
        )
    return (
        df.groupby(smiles_col, as_index=False)[target_col]
        .mean()
        .reset_index(drop=True)
    )
