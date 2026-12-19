"""Dataset loading utilities for curationverse."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ESOL_URL = (
    "https://raw.githubusercontent.com/deepchem/deepchem/master/"
    "datasets/delaney-processed.csv"
)
BBBP_URLS = [
    "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/BBBP.csv",
    "https://raw.githubusercontent.com/deepchem/deepchem/master/datasets/BBBP.csv",
]


def _download_first(urls: list[str], dest: Path) -> None:
    last_err = None
    for url in urls:
        try:
            print(f"Trying {url} ...")
            df = pd.read_csv(url)
            df.to_csv(dest, index=False)
            print(f"  ok: {len(df)} rows, columns={list(df.columns)}")
            return
        except Exception as e:
            print(f"  failed: {e}")
            last_err = e
    raise RuntimeError(f"All URLs failed. Last error: {last_err}")


def load_esol(raw_dir: str | Path = "data/raw") -> pd.DataFrame:
    """Download (once) and load the ESOL solubility dataset."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    csv_path = raw_dir / "esol.csv"

    if not csv_path.exists():
        print(f"Downloading ESOL from {ESOL_URL} ...")
        pd.read_csv(ESOL_URL).to_csv(csv_path, index=False)

    df = pd.read_csv(csv_path)
    df = df.rename(
        columns={
            "smiles": "smiles",
            "measured log solubility in mols per litre": "target",
        }
    )
    return df[["smiles", "target"]].copy()


def load_bbbp(raw_dir: str | Path = "data/raw") -> pd.DataFrame:
    """Download (once) and load the BBBP blood-brain barrier dataset.

    Returns a DataFrame with columns smiles and target (0 = inactive, 1 = active).
    """
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    csv_path = raw_dir / "bbbp.csv"

    if not csv_path.exists():
        print("Downloading BBBP ...")
        _download_first(BBBP_URLS, csv_path)

    df = pd.read_csv(csv_path)

    smiles_candidates = [c for c in df.columns if "smiles" in c.lower()]
    if smiles_candidates:
        smiles_col = smiles_candidates[0]
    elif "name" in df.columns:
        smiles_col = "name"
    else:
        raise ValueError(
            f"Cannot find SMILES column. Columns: {list(df.columns)}"
        )

    label_candidates = ["p_np", "label", "y", "activity"]
    label_col = next((c for c in label_candidates if c in df.columns), None)
    if label_col is None:
        for c in df.columns:
            if c.lower() in label_candidates:
                label_col = c
                break
    if label_col is None:
        raise ValueError(
            f"Cannot find label column. Columns: {list(df.columns)}"
        )

    out = df[[smiles_col, label_col]].rename(
        columns={smiles_col: "smiles", label_col: "target"}
    )
    out["target"] = out["target"].astype(int)
    return out.reset_index(drop=True)


if __name__ == "__main__":
    df_esol = load_esol()
    print(f"ESOL rows: {len(df_esol)}  "
          f"target min/mean/max: "
          f"{df_esol['target'].min():.3f} / "
          f"{df_esol['target'].mean():.3f} / "
          f"{df_esol['target'].max():.3f}")
    print()

    df_bbbp = load_bbbp()
    print(f"BBBP rows: {len(df_bbbp)}")
    print(f"BBBP target counts: {df_bbbp['target'].value_counts().to_dict()}")
    print(f"BBBP positive rate: {df_bbbp['target'].mean():.3f}")
    print()
    print("BBBP first 3 rows:")
    print(df_bbbp.head(3).to_string(index=False))
