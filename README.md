# curationverse

**Does molecular data curation affect the reliability of conformal prediction under scaffold shift - and can aggregate coverage hide class-specific failures?**

Findings from the final audit (tie-break ordering, random-split control, hierarchical bootstrap, paired comparisons):

- **Scaffold shift dominates on ESOL.** All eight curation pipelines deliver 0.773-0.778 coverage against nominal 0.90; the same model on a random split achieves 0.910 [0.875, 0.941] (95% CI), so the shortfall is attributable to scaffold shift. Hierarchical 95% CIs exclude 0.90 for every pipeline.
- **Aggregate coverage hides class-conditional collapse on BBBP.** Marginal coverage is 0.869-0.885; positive-class 0.978-0.982; negative-class 0.323-0.425; positive-minus-negative gap 0.556-0.656 (all 95% CIs exclude 0). On a random split the negative class reaches 0.593 [0.505, 0.680] while the marginal is 0.894: imbalance drives the collapse; scaffold shift compounds it.
- **No curation effect is detectable after paired comparisons.** All paired hierarchical CIs include zero (equivalence margins <= 0.058 on BBBP shared negatives, <= 0.011 on ESOL; differences larger than ~6 points (BBBP) or ~1 point (ESOL) are excluded, smaller differences cannot be excluded). The earlier apparent effect (strip improves negatives from 0.359 to 0.417 unpaired) is test-set composition: on the 61 shared negatives the difference is +0.025 [-0.000, 0.058] (sign reverses).
- **Ordering artifact:** sorting rows by raw SMILES before splitting creates spurious curation effects; fixed by sorting on (InChIKey, target, SMILES) and canonicalizing before featurization. Permutation-invariance tests confirm row-order invariance.

## Headline results

### ESOL (regression, log solubility, n=1128)

Scaffold split (zero scaffold overlap), 20 calibration seeds per variant, nominal coverage 0.90. Brackets: 95% hierarchical bootstrap CI over seeds and test molecules (B=1000).

| variant | n | n_test | coverage [95% CI] | width |
|---|---:|---:|---:|---:|
| raw | 1128 | 226 | 0.773 [0.719, 0.822] | 3.74 +/- 0.21 |
| strip | 1128 | 226 | 0.773 [0.719, 0.822] | 3.74 +/- 0.21 |
| std | 1128 | 226 | 0.778 [0.724, 0.828] | 3.77 +/- 0.20 |
| strip+std | 1128 | 226 | 0.778 [0.724, 0.828] | 3.77 +/- 0.20 |
| dedup | 1128 | 226 | 0.773 [0.719, 0.822] | 3.74 +/- 0.21 |
| std+dedup | 1117 | 223 | 0.775 [0.726, 0.824] | 3.74 +/- 0.24 |
| strip+dedup | 1117 | 223 | 0.778 [0.729, 0.827] | 3.75 +/- 0.24 |
| strip+std+dedup | 1117 | 223 | 0.775 [0.726, 0.824] | 3.74 +/- 0.24 |
| **random split (raw)** | 1128 | 226 | **0.910 [0.875, 0.941]** | --- |

**Takeaway:** nominal 0.90 is outside every CI; the random split reaches 0.910, so the shortfall is scaffold shift. Curation differences are not significant (paired raw-strip 0.000 [0.000, 0.000]; raw-std -0.005 [-0.011, 0.000]). Because ESOL is salt-free, the <=0.005 spread across its variants is the noise floor of the comparison procedure.

### BBBP (classification, blood-brain barrier, n=2050, 76% positive)

Scaffold split, 20 seeds, nominal 0.90. Prediction sets are almost always singletons (avg set size 1.005-1.031).

| variant | n | n_test | marginal | positive | negative [95% CI] | pos-neg [95% CI] | avg set size |
|---|---:|---:|---:|---:|---:|---:|---:|
| raw | 2050 | 410 | 0.877 | 0.982 | 0.359 [0.262, 0.465] | 0.622 [0.509, 0.734] | 1.025 |
| strip | 2039 | 408 | 0.881 | 0.978 | 0.417 [0.304, 0.532] | 0.561 [0.452, 0.670] | 1.006 |
| std | 2039 | 408 | 0.885 | 0.981 | 0.425 [0.324, 0.529] | 0.556 [0.449, 0.664] | 1.031 |
| strip+std | 2039 | 408 | 0.881 | 0.979 | 0.419 [0.306, 0.533] | 0.560 [0.451, 0.670] | 1.005 |
| dedup | 2050 | 410 | 0.877 | 0.982 | 0.359 [0.262, 0.465] | 0.622 [0.509, 0.734] | 1.025 |
| std+dedup | 1975 | 395 | 0.869 | 0.978 | 0.334 [0.231, 0.446] | 0.645 [0.531, 0.753] | 1.010 |
| strip+dedup | 1972 | 394 | 0.869 | 0.979 | 0.323 [0.222, 0.432] | 0.656 [0.548, 0.762] | 1.007 |
| strip+std+dedup | 1972 | 394 | 0.869 | 0.978 | 0.325 [0.223, 0.431] | 0.653 [0.539, 0.759] | 1.008 |

**Random-split control:** marginal 0.894 [0.867, 0.917], positive 0.980, negative 0.593 [0.505, 0.680] (n_neg=92), avg set size 1.036. The class-conditional collapse therefore appears even without scaffold shift; scaffold shift compounds it (negative 0.593 -> 0.323-0.425). The control uses the same model, calibration fraction, seeds, and hierarchical bootstrap; its test set has 92 negatives (vs 66-71 under scaffold split), so comparisons are across different test sets, not paired.

**Takeaway:** every pos-neg gap CI excludes 0; marginal coverage looks near-nominal while the negative class is broken.


## Mondrian (class-conditional) remedy (BBBP raw variant)

| method | split | marginal | positive | negative [95% CI] | avg set size |
|---|---|---:|---:|---:|---:|
| LAC | scaffold | 0.877 | 0.982 | 0.359 [0.262, 0.465] | 1.025 |
| LAC | random | 0.894 | 0.980 | 0.593 [0.505, 0.680] | 1.036 |
| Mondrian | scaffold | 0.854 | 0.874 | 0.757 [0.671, 0.841] | 1.305 |
| Mondrian | random | 0.911 | 0.915 | 0.895 [0.837, 0.942] | 1.224 |

Class-conditional calibration restores negative coverage to ~0.90 on the random split but only 0.757 under scaffold shift; the residual (~0.14) is the shift-driven part. Cost: average set size rises from 1.036 to 1.224 (random) and 1.025 to 1.305 (scaffold).

## Paired curation differences (negative result)

Aligned on shared molecules; 95% hierarchical bootstrap CI over seeds and shared molecules.

| comparison | diff [95% CI] | n paired | equiv. margin |
|---|---:|---:|---:|
| ESOL raw - strip | +0.000 [0.000, 0.000] | 226 | 0.000 |
| ESOL raw - std | -0.005 [-0.011, 0.000] | 226 | 0.011 |
| BBBP neg raw - strip | +0.025 [-0.000, 0.058] | 61 | 0.058 |
| BBBP neg raw - std | +0.002 [-0.034, 0.036] | 64 | 0.036 |
| BBBP neg std - (std+dedup) | -0.002 [-0.043, 0.038] | 60 | 0.043 |
| BBBP neg strip - (strip+dedup) | -0.013 [-0.050, 0.024] | 59 | 0.050 |

**Why the old "strip helps" reading was wrong:** raw has 69 negatives, strip has 71, and they share 61. On shared negatives the difference reverses (+0.025, CI includes 0). The unpaired gap (0.359 vs 0.417) is test-set composition, not chemistry. A difference larger than 0.058 on BBBP shared negatives (or 0.011 on ESOL) would have been detected.

## Data-quality findings

- BBBP contains 10 standardized scaffold groups with conflicting labels (20 rows).
- Standardization creates 124 duplicate rows across 60 SMILES groups in BBBP (107 positive, 17 negative).
- Salt stripping and standardization drop the same 11 invalid SMILES (2050 -> 2039); salt stripping changes chemistry (InChIKey) for 98 BBBP molecules, standardization for 1.
- ESOL: salt stripping drops 0 rows (salt-free); standardization creates 11 duplicates (1128 -> 1117); standardization changes the RDKit graph for 4 molecules without changing the InChIKey.

## Reproduce

```bash
uv sync --extra dev
uv run python -m curationverse.multiverse                  # ESOL grid, 20 seeds
uv run python -m curationverse.multiverse_classification   # BBBP grid, 20 seeds
uv run python experiments/bootstrap_hier.py                # hierarchical bootstrap + paired diffs
uv run python experiments/gap_ci.py                        # pos-neg gap CIs
uv run python experiments/random_split_baseline.py         # random-split control
uv run python experiments/random_split_repeated.py        # 10 random splits x 10 seeds
uv run python experiments/mondrian.py                      # class-conditional remedy (BBBP)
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

- Not a claim that curation never matters. Paired comparisons bound any difference to <= 0.058 (BBBP shared negatives) and <= 0.011 (ESOL) at this sample size; larger effects would have been detected.
- Not a new model. The novelty is the evaluation protocol: full-factorial curation grid, scaffold split with stable ordering, random-split control, class-conditional coverage, hierarchical bootstrap, paired comparisons, and a reproducible CLI.

## Citation

If you use this, please cite the repository (see `CITATION.cff`).

## License

MIT.
