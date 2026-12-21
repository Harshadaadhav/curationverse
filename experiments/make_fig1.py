"""Figure 1: ESOL hierarchical coverage CIs across curation variants."""

import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

RESULTS = Path("experiments/results/bootstrap_hier_cis.parquet")
OUT = Path("paper/figures/fig1_esol_multiverse.png")

df = pd.read_parquet(RESULTS)
esol = df[df["dataset"] == "ESOL"].sort_values("mean").reset_index(drop=True)

fig, ax = plt.subplots(figsize=(10, 5))
y_pos = list(range(len(esol)))
vals = esol["mean"].values
lo = vals - esol["ci_lo"].values
hi = esol["ci_hi"].values - vals

ax.barh(y_pos, vals, color="#4C72B0", edgecolor="black", alpha=0.9)
ax.errorbar(vals, y_pos, xerr=[lo, hi], fmt="none", ecolor="black", capsize=4)

for i, row in esol.iterrows():
    ax.text(row["ci_hi"] + 0.005, i, f"{row['mean']:.3f}", va="center", fontsize=9)

ax.axvline(0.90, color="red", linestyle="--", linewidth=1.5, label="Nominal coverage (0.90)")
ax.set_yticks(y_pos)
ax.set_yticklabels(esol["variant"])
ax.set_xlabel("Empirical coverage on scaffold-shifted test set (95% hierarchical bootstrap CI)")
ax.set_xlim(0.60, 0.95)
ax.set_title(
    "ESOL: all curation variants under-cover under scaffold shift\n"
    "(hierarchical 95% CIs, 20 seeds, B=1000; curation differences not significant)"
)
ax.legend(loc="lower right")

fig.tight_layout()
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=200)
print(f"Saved {OUT}")
