# curationverse

**Does conformal prediction coverage survive molecular data-curation pipeline changes under scaffold shift?**

Short answer from our experiments: **no.** Under scaffold shift, nominal 90% conformal
intervals deliver ~77–79% coverage on ESOL regression, and ~87–89% *marginal* coverage on
BBBP classification — but that marginal number hides a class-conditional collapse
(positive class ~98%, negative class ~33–46%). Curation choices move coverage by up to
~13 points on the minority class, and the direction of the effect can flip when a second
curation step is applied.

## Headline results

### ESOL (regression, log solubility, n=1128)

Scaffold split (zero scaffold overlap), 20 calibration seeds per variant, nominal coverage 0.90.

| variant | n | n_test | coverage | interval width |
|---|---:|---:|---:|---:|
| raw | 1128 | 226 | 0.772 ± 0.038 | 3.79 ± 0.37 |
| strip | 1128 | 226 | 0.784 ± 0.025 | 3.76 ± 0.31 |
| std | 1128 | 226 | 0.785 ± 0.026 | 3.77 ± 0.31 |
| strip+std | 1128 | 226 | 0.785 ± 0.026 | 3.77 ± 0.31 |
| dedup | 1128 | 226 | 0.772 ± 0.038 | 3.79 ± 0.37 |
| std+dedup | 1117 | 223 | 0.789 ± 0.028 | 3.86 ± 0.35 |
| strip+dedup | 1117 | 223 | 0.790 ± 0.029 | 3.87 ± 0.33 |
| strip+std+dedup | 1117 | 223 | 0.789 ± 0.028 | 3.86 ± 0.35 |

**Takeaway:** scaffold shift breaks coverage by ~12–13 points on every pipeline.
Curation moves coverage by ~2 points, and it buys coverage by widening intervals.

### BBBP (classification, blood–brain barrier, n=2050, 76% positive)

Scaffold split, 20 calibration seeds per variant, nominal coverage 0.90. Prediction sets are
almost always singletons (avg set size 1.01–1.03).

| variant | n | n_test | marginal | positive class | negative class | avg set size |
|---|---:|---:|---:|---:|---:|---:|
| raw | 2050 | 410 | 0.872 ± 0.012 | 0.982 | 0.330 | 1.022 |
| strip | 2039 | 408 | 0.890 ± 0.009 | 0.982 | 0.458 | 1.029 |
| std | 2039 | 408 | 0.887 ± 0.009 | 0.982 | 0.437 | 1.027 |
| strip+std | 2039 | 408 | 0.892 ± 0.007 | 0.983 | 0.461 | 1.033 |
| dedup | 2050 | 410 | 0.872 ± 0.012 | 0.982 | 0.330 | 1.022 |
| std+dedup | 1975 | 395 | 0.869 ± 0.009 | 0.980 | 0.327 | 1.014 |
| strip+dedup | 1972 | 394 | 0.871 ± 0.011 | 0.979 | 0.333 | 1.009 |
| strip+std+dedup | 1972 | 394 | 0.871 ± 0.011 | 0.978 | 0.340 | 1.012 |

**Takeaway:** the marginal number looks healthy. It is carried entirely by the majority
class. Minority-class coverage is 33–46%, and adding dedup *after* standardization
kills the ~11-point gain that standardization alone produced.

### Data-quality findings

- **BBBP contains 10 standardized scaffold groups with conflicting labels** (20 rows,
  same molecule labeled both active and inactive). Conformal calibration assumes
  consistent labels; BBBP quietly violates that.
- **Standardization creates 124 duplicate rows across 60 SMILES groups in BBBP**
  (107 positive, 17 negative), and 11 duplicates in ESOL.
- **`strip_salts` changes 0 rows on ESOL** (it is a salt-free dataset) but still alters
  the canonical SMILES strings of many molecules — an honest caveat for any
  curation-based comparison.

## Reproduce

```bash
uv sync --extra dev
uv run python -m curationverse.multiverse                  # ESOL grid, 20 seeds
uv run python -m curationverse.multiverse_classification   # BBBP grid, 20 seeds
uv run python experiments/make_fig1.py
uv run python experiments/make_fig2.py
uv run pytest -q
