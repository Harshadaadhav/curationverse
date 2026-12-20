"""Molecular feature generation for curationverse."""

from __future__ import annotations

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator


def ecfp4_matrix(smiles_list, radius: int = 2, n_bits: int = 2048) -> np.ndarray:
    """Convert SMILES list to dense ECFP4 fingerprint matrix (n_samples, n_bits)."""
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    rows = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
        if mol is not None:
            canon = Chem.MolToSmiles(mol, canonical=True)
            mol = Chem.MolFromSmiles(canon)
        arr = np.zeros(n_bits, dtype=np.float32)
        if mol is not None:
            fp = gen.GetFingerprint(mol)
            DataStructs.ConvertToNumpyArray(fp, arr)
        rows.append(arr)
    return np.vstack(rows)
