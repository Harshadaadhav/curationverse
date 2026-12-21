"""Regenerate Figures 1-3 from the hierarchical bootstrap parquets."""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

ORDER = ["raw", "strip", "std", "strip+std", "dedup",
         "std+dedup", "strip+dedup", "strip+std+dedup"]
C_BLUE, C_ORANGE, C_GREEN, C_RED = "#0072B2", "#E69F00", "#009E73", "#D55E00"

cis = pd.read_parquet("experiments/results/bootstrap_hier_cis.parquet")
rand = pd.read_parquet("experiments/results/random_split_baseline.parquet")
diffs = pd.read_parquet("experiments/results/bootstrap_hier_diffs.parquet")

figdir = Path("paper/figures")
figdir.mkdir(parents=True, exist_ok=True)


def save(fig, name):
    fig.savefig(figdir / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(figdir / f"{name}.png", dpi=200, bbox_inches="tight")
    print("saved", name)


def row(ds, variant, metric):
    r = cis[(cis["dataset"] == ds) & (cis["variant"] == variant) & (cis["metric"] == metric)]
    return float(r["mean"].iloc[0]), float(r["ci_lo"].iloc[0]), float(r["ci_hi"].iloc[0])


# ---------- Figure 1: ESOL dot-and-whisker ----------
fig, ax = plt.subplots(figsize=(8, 4.2))
ys = np.arange(len(ORDER))
for i, v in enumerate(ORDER):
    m, lo, hi = row("ESOL", v, "coverage")
    ax.errorbar(m, i, xerr=[[m - lo], [hi - m]], fmt="o", color=C_BLUE, capsize=3, ms=5)
    ax.text(hi + 0.004, i, f"{m:.3f}", va="center", fontsize=8)

r_esol = rand[(rand["dataset"] == "ESOL") & (rand["metric"] == "coverage")].iloc[0]
y_rand = len(ORDER) + 0.5
ax.errorbar(float(r_esol["mean"]), y_rand,
            xerr=[[float(r_esol["mean"]) - float(r_esol["ci_lo"])],
                  [float(r_esol["ci_hi"]) - float(r_esol["mean"])]],
            fmt="s", color=C_ORANGE, capsize=3, ms=5, label="random-split control (raw)")
ax.axvline(0.90, color="red", ls="--", lw=1.2, label="nominal 0.90")
ax.set_yticks(list(ys) + [y_rand])
ax.set_yticklabels(ORDER + ["random split (raw)"], fontsize=8)
ax.invert_yaxis()
ax.set_xlim(0.70, 0.95)
ax.set_xlabel("empirical coverage (95% hierarchical bootstrap CI)")
ax.legend(loc="lower right", fontsize=7, frameon=False)
save(fig, "fig1_esol_multiverse")


# ---------- Figure 2: BBBP class-conditional dot-and-whisker ----------
metrics = [("marginal", C_BLUE, "marginal"),
           ("positive", C_GREEN, "positive class (76%)"),
           ("negative", C_RED, "negative class (24%)")]
fig, ax = plt.subplots(figsize=(11, 4.6))
xs = np.arange(len(ORDER))
offsets = [-0.25, 0.0, 0.25]
for (metric, color, label), off in zip(metrics, offsets):
    for i, v in enumerate(ORDER):
        m, lo, hi = row("BBBP", v, metric)
        ax.errorbar(i + off, m, yerr=[[m - lo], [hi - m]],
                    fmt="o", color=color, capsize=2, ms=4, label=label if i == 0 else None)
# random-split control group
xr = len(ORDER)
for (metric, color, label), off in zip(metrics, offsets):
    rr = rand[(rand["dataset"] == "BBBP") & (rand["metric"] == metric)].iloc[0]
    ax.errorbar(xr + off, float(rr["mean"]),
                yerr=[[float(rr["mean"]) - float(rr["ci_lo"])],
                      [float(rr["ci_hi"]) - float(rr["mean"])]],
                fmt="s", color=color, capsize=2, ms=4)
ax.axhline(0.90, color="red", ls="--", lw=1.2, label="nominal 0.90")
ax.set_xticks(list(xs) + [xr])
ax.set_xticklabels(ORDER + ["random split (raw)"], rotation=30, ha="right", fontsize=8)
ax.set_ylim(0.0, 1.05)
ax.set_ylabel("empirical coverage (95% hierarchical bootstrap CI)")
ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=7, frameon=False)
save(fig, "fig2_bbbp_multiverse")


# ---------- Figure 3: paired-difference forest plot ----------
fig, ax = plt.subplots(figsize=(8, 3.4))
ys = np.arange(len(diffs))
labels = []
for i, r in diffs.iterrows():
    lab = f"{r['a']} − {r['b']}"
    labels.append(lab.replace("BBBP/", "").replace("/negative", " neg").replace("ESOL/", ""))
    ax.errorbar(float(r["diff"]), i,
                xerr=[[float(r["diff"]) - float(r["ci_lo"])],
                      [float(r["ci_hi"]) - float(r["diff"])]],
                fmt="o", color=C_BLUE, capsize=3, ms=5)
    ax.text(float(r["ci_hi"]) + 0.004, i, f"{float(r['diff']):+.3f}", va="center", fontsize=8)
ax.axvline(0.0, color="black", lw=1.0)
ax.set_yticks(ys)
ax.set_yticklabels(labels, fontsize=8)
ax.invert_yaxis()
ax.set_xlim(-0.08, 0.12)
ax.set_xlabel("paired coverage difference (95% hierarchical bootstrap CI)")
save(fig, "fig3_paired_differences")
