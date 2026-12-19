"""Figure 2: BBBP class-conditional conformal coverage across curation variants."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS = Path("experiments/results/bbbp_multiverse.parquet")
OUT = Path("paper/figures/fig2_bbbp_multiverse.png")


def main() -> None:
    df = pd.read_parquet(RESULTS).sort_values("coverage_neg_mean")

    variants = df["variant"].tolist()
    x = np.arange(len(variants))
    width = 0.27

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(x - width, df["coverage_mean"], width,
           yerr=df["coverage_std"], capsize=3,
           label="marginal", color="#4C72B0", edgecolor="black")
    ax.bar(x, df["coverage_pos_mean"], width,
           yerr=df["coverage_pos_std"], capsize=3,
           label="positive class (76%)", color="#55A868", edgecolor="black")
    ax.bar(x + width, df["coverage_neg_mean"], width,
           yerr=df["coverage_neg_std"], capsize=3,
           label="negative class (24%)", color="#C44E52", edgecolor="black")

    ax.axhline(0.90, color="red", linestyle="--", linewidth=1.5,
               label="nominal coverage (0.90)")
    ax.set_xticks(x)
    ax.set_xticklabels(variants, rotation=30, ha="right")
    ax.set_ylabel("empirical coverage")
    ax.set_ylim(0, 1.05)
    ax.set_title(
        "BBBP: marginal conformal coverage hides class-conditional failure\n"
        "(20 seeds per variant; error bars = 1 SD across calibration splits)"
    )
    ax.legend(loc="lower right", fontsize=8, ncol=2)

    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
