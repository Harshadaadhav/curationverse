# curationverse

**Does molecular data curation affect the reliability of conformal prediction under scaffold shift — and can aggregate coverage hide class-specific failures?**

Findings from the full audit:

- **Scaffold shift dominates.** On ESOL (regression), all eight curation pipelines deliver 0.772–0.781 coverage against nominal 0.90; the 95% bootstrap CI excludes 0.90 for every variant (largest CI upper bound 0.830).
- **Aggregate coverage hides class-conditional collapse.** On BBBP (76% positive), marginal coverage is 0.869–0.885, while positive-class coverage is 0.978–0.982 and negative-class coverage is 0.323–0.427. The positive−negative gap is 0.554–0.656 and its 95% CI excludes zero for every pipeline.
- **Curation effect: not statistically detectable** at this sample size. After fixing an ordering artifact, every pairwise curation difference has a 95% CI containing zero (ESOL raw−strip = 0.000 [−0.070, 0.068]; BBBP negative raw−strip = −0.060 [−0.212, 0.096]; std−std+dedup = +0.094 [−0.055, 0.237]). Negative test sets are 66–71 molecules, so moderate effects cannot be ruled out.
- **Ordering artifact:** sorting rows by raw SMILES before splitting creates spurious curation effects (canonicalization rewrites SMILES without changing chemistry). This repo sorts by InChIKey and canonicalizes before scaffold/fingerprint computation.

## Headline results

### ESOL (regression, log solubility, n=1128)

Scaffold split (zero scaffold overlap), 20 calibration seeds per variant, nominal coverage 0.90. Brackets: 95% bootstrap CI over test molecules (B=1000, averaged over seeds).

| variant | n | n_test | coverage [95% CI] | width |
|---|---:|---:|---:|---:|
| raw | 1128 | 226 | 0.776 [0.719, 0.825] | 3.74 ± 0.20 |
| strip | 1128 | 226 | 0.776 [0.719, 0.825] | 3.74 ± 0.20 |
| std | 1128 | 226 | 0.781 [0.725, 0.830] | 3.78 ± 0.23 |
| strip+std | 1128 | 226 | 0.781 [0.725, 0.830] | 3.78 ± 0.23 |
| dedup | 1128 | 226 | 0.772 [0.716, 0.822] | 3.72 ± 0.22 |
| std+dedup | 1117 | 223 | 0.775 [0.726, 0.824] | 3.74 ± 0.24 |
| strip+dedup | 1117 | 223 | 0.778 [0.730, 0.826] | 3.75 ± 0.24 |
| strip+std+dedup | 1117 | 223 | 0.775 [0.726, 0.824] | 3.74 ± 0.24 |

**Takeaway:** nominal 0.90 is outside every CI; curation differences are not significant (raw−strip 0.000 [−0.070, 0.068]; raw−std −0.005 [−0.073, 0.062]). Standardization widens intervals 3.74→3.78.

### BBBP (classification, blood–brain barrier, n=2050, 76% positive)

Scaffold split, 20 seeds, nominal 0.90. Prediction sets are almost always singletons (avg set size 1.006–1.031).

| variant | n | n_test | marginal | positive | negative [95% CI] | pos−neg [95% CI] | avg set size |
|---|---:|---:|---:|---:|---:|---:|---:|
| raw | 2050 | 410 | 0.876 | 0.982 | 0.355 [0.251, 0.452] | 0.627 [0.516, 0.735] | 1.024 |
| strip | 2039 | 408 | 0.881 | 0.979 | 0.415 [0.311, 0.520] | 0.564 [0.451, 0.673] | 1.006 |
| std | 2039 | 408 | 0.885 | 0.982 | 0.427 [0.325, 0.533] | 0.554 [0.455, 0.668] | 1.031 |
| strip+std | 2039 | 408 | 0.881 | 0.979 | 0.414 [0.309, 0.520] | 0.565 [0.455, 0.674] | 1.006 |
| dedup | 2050 | 410 | 0.876 | 0.982 | 0.355 [0.249, 0.453] | 0.627 [0.516, 0.734] | 1.025 |
| std+dedup | 1975 | 395 | 0.869 | 0.978 | 0.334 [0.232, 0.445] | 0.645 [0.527, 0.754] | 1.010 |
| strip+dedup | 1972 | 394 | 0.869 | 0.979 | 0.323 [0.226, 0.431] | 0.656 [0.540, 0.753] | 1.007 |
| strip+std+dedup | 1972 | 394 | 0.869 | 0.978 | 0.325 [0.227, 0.436] | 0.653 [0.535, 0.753] | 1.008 |

**Takeaway:** every pos−neg gap CI excludes 0; curation differences on negative coverage are not significant (raw−strip −0.060 [−0.212, 0.096]; std−std+dedup +0.094 [−0.055, 0.237]).

## Curation differences (negative result)

- ESOL raw − strip: +0.000 [−0.070, +0.068]
- ESOL raw − std: −0.005 [−0.073, +0.062]
- BBBP negative raw − strip: −0.060 [−0.212, +0.096]
- BBBP negative raw − std: −0.072 [−0.216, +0.075]
- BBBP negative std − std+dedup: +0.094 [−0.055, +0.237]
- BBBP negative strip − strip+dedup: +0.092 [−0.071, +0.237]

## Data-quality findings

- BBBP contains 10 standardized scaffold groups with conflicting labels (20 rows).
- Standardization creates 124 duplicate rows across 60 SMILES groups in BBBP (107 positive, 17 negative).
- Salt stripping and standardization drop the same 11 invalid SMILES (2050 → 2039); salt stripping changes chemistry (InChIKey) for 98 BBBP molecules, standardization for 1.
- ESOL: salt stripping drops 0 rows (salt-free); standardization creates 11 duplicates (1128 → 1117); standardization changes the RDKit graph for 4 molecules without changing the InChIKey.

## Reproduce

```bash
uv sync --extra dev
uv run python -m curationverse.multiverse                  # ESOL grid, 20 seeds
uv run python -m curationverse.multiverse_classification   # BBBP grid, 20 seeds
uv run python experiments/bootstrap_cis.py                 # bootstrap CIs
uv run python experiments/make_fig1.py
uv run python experiments/make_fig2.py
uv run pytest -q

```

## Use the audit tool on your own data

```bash
uv run curationverse audit your.csv --task regression --seeds 5
uv run curationverse audit your.csv --task classification --seeds 5
```

The CSV needs a `smiles` column and a `target` column. Output: `audit_report/audit_summary.csv` and `audit_report/report.html`.

## Figures

![ESOL conformal coverage across curation variants](paper/figures/fig1_esol_multiverse.png)

![BBBP class-conditional coverage across curation variants](paper/figures/fig2_bbbp_multiverse.png)

## What this is not

- Not a claim that curation never matters. At negative test n=66-71, the minimum detectable minority-class difference is ~15 points.
- Not a new model. The novelty is the evaluation protocol: full-factorial curation grid, scaffold split, class-conditional coverage, bootstrap CIs, and a reproducible CLI.

## Citation

If you use this, please cite the repository (see `CITATION.cff`).

## License

MIT.
