"""Stable molecule key for order-independent splitting."""

from rdkit import Chem


def stable_key(smiles: str) -> str:
    """Return InChIKey when possible, else the raw SMILES string."""
    if not isinstance(smiles, str) or not smiles.strip():
        return ""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return smiles
    try:
        key = Chem.MolToInchiKey(mol)
        return key if key else smiles
    except Exception:
        return smiles
