"""Figure 1: conformal coverage across the ESOL curation multiverse."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

RESULTS = Path("experiments/results/esol_multiverse.parquet")
OUT = Path("paper/figures/fig1_esol_multiverse.png")


def main() -> None:
    df = pd.read_parquet(RESULTS).sort_values("coverage_mean")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.barh(
        df["variant"],
        df["coverage_mean"],
        xerr=df["coverage_std"],
        color="#4C72B0",
        edgecolor="black",
        capsize=4,
    )

    ax.axvline(0.90, color="red", linestyle="--", linewidth=1.5,
               label="Nominal coverage (0.90)")
    ax.set_xlabel("Empirical coverage on scaffold-shifted test set")
    ax.set_xlim(0.60, 1.0)
    ax.set_title(
        "ESOL: all curation variants under-cover under scaffold shift\n"
        "(curation differences not significant; 20 seeds; error bars = 1 SD)"
    )
    ax.legend(loc="lower right")

    for bar, val in zip(bars, df["coverage_mean"]):
        ax.text(val + 0.005, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=8)

    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
