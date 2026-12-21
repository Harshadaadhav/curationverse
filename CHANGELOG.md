# Changelog

## v0.3.0
- Added random-split control: ESOL 0.910 [0.875, 0.941]; BBBP random marginal 0.894, negative 0.593 [0.505, 0.680] (different test sets, not paired).
- Reframed finding 2: class-conditional collapse is imbalance-driven and compounded by scaffold shift.
- Replaced fixed-fold bootstrap with hierarchical bootstrap (seeds + molecules).
- Added paired comparisons on shared molecules; all paired negative-class CIs include zero; equivalence margins <=0.058 (BBBP) and <=0.011 (ESOL); differences larger than ~6 points (BBBP) or ~1 point (ESOL) are excluded.
- Added permutation-invariance tests (12 tests total).
- Fixed stale figure titles; revised paper and README.

## v0.2.0
- Fixed ordering artifact (sort by InChIKey; canonicalize before scaffold/fingerprint).
- Added bootstrap CIs; reported negative result on curation.

## v0.1.0
- Initial release: curation multiverse, scaffold split, conformal prediction, CLI, figures.
