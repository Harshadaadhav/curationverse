"""Figure 2: BBBP class-conditional coverage with hierarchical CIs."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

RESULTS = Path("experiments/results/bootstrap_hier_cis.parquet")
OUT = Path("paper/figures/fig2_bbbp_multiverse.png")

df = pd.read_parquet(RESULTS)
bbbp = df[df["dataset"] == "BBBP"].copy()

neg = bbbp[bbbp["metric"] == "negative"].sort_values("mean")
variants = neg["variant"].tolist()


def get(metric, variant):
    row = bbbp[(bbbp["metric"] == metric) & (bbbp["variant"] == variant)].iloc[0]
    return row["mean"], row["ci_lo"], row["ci_hi"]


fig, ax = plt.subplots(figsize=(12, 5))
x = np.arange(len(variants))
width = 0.27

for offset, metric, color, label in [
    (-width, "marginal", "#4C72B0", "marginal"),
    (0, "positive", "#55A868", "positive class (76%)"),
    (width, "negative", "#C44E52", "negative class (24%)"),
]:
    means, err_lo, err_hi = [], [], []
    for v in variants:
        m, lo, hi = get(metric, v)
        means.append(m)
        err_lo.append(m - lo)
        err_hi.append(hi - m)
    ax.bar(x + offset, means, width, color=color, edgecolor="black",
           yerr=[err_lo, err_hi], capsize=2, label=label)

ax.axhline(0.90, color="red", linestyle="--", linewidth=1.5, label="nominal 0.90")
ax.set_xticks(x)
ax.set_xticklabels(variants, rotation=30, ha="right")
ax.set_ylabel("empirical coverage (95% hierarchical bootstrap CI)")
ax.set_ylim(0, 1.05)
ax.set_title(
    "BBBP: marginal coverage hides class-conditional collapse\n"
    "(hierarchical 95% CIs; pos-neg gap excludes zero for every variant)"
)
ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8, frameon=False)

fig.tight_layout()
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=200)
print(f"Saved {OUT}")
