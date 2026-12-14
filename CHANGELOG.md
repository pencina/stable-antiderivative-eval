# Changelog

## 2.0.0 — revised manuscript (AIMS Mathematics, December 2026)

This version accompanies the revised manuscript and replaces the scripts of
versions 1.x, which reproduced the originally submitted version.

### Added
- `stable_eval.py`: reference implementation of the adaptive evaluation scheme
  (Algorithm 1 of the revised manuscript). It combines a divided-difference
  form of the substitution antiderivative (with `expm1`/`log1p`), two
  Pfaff-transformed positive-term series with remainder bounds, and dispatch by
  a computed condition number. Each value is returned with an a priori
  relative-error estimate (an empirically validated model, not a proved bound)
  and a status. Out-of-range results are classified from the final product,
  with exact binary64 thresholds:
  - `overflow` only if the value rounds to infinity;
  - `underflow` only if it rounds to zero;
  - `range` within the evaluation uncertainty of a threshold.

  A normal result whose estimate is 1 or larger is returned without a value
  (`nan`, estimate `inf`): it has no significant digit, and the computed
  condition number behind the estimate is then itself unreliable.
- `run_experiments.py` (experiments E1–E7: predictor validation in double and
  single precision for m = 1..4, exponents near the logarithmic cases, series
  termination, threshold and kappa_max sensitivity, comparison with
  alternatives, reference checks, error distributions), `extra_numbers.py`,
  `make_figures.py`.
- Tests:
  - `test_targeted.py`: domain checks, large n with x + b/a close to 1, scale
    invariance;
  - `stress_test.py`: seeds 7, 11 and 23;
  - `test_large_m.py`: m up to 1e5;
  - `test_range.py`: results next to the binary64 limits.
- `audit/`: independent-reference audit suites, with two independent
  multiprecision references per input (including `mpmath.betainc` with a
  negative second parameter and tanh–sinh quadrature).
- `cas/`: computer-algebra output scripts, moved from the repository root.
- `regenerate_all.sh`: regenerates every result file, figure and audit table.
- `CITATION.cff`, `requirements.txt` and `cas/requirements-cas.txt`.
- The result files and figures produced by `regenerate_all.sh`.

### Removed
- `reproduce_alpha_validation.py`, `reproduce_exp_example.py`, `worst_case.py`
  and `verification_checks.py`. They reproduced the originally submitted
  version, and their content is covered by `run_experiments.py` and
  `extra_numbers.py`. They remain available in versions 1.0 and 1.1.

## 1.1 — 2026-07-12
- Figure 1 legend: "CAS default" replaced by "parts form"; Zenodo metadata added.

## 1.0 — 2026-07-11
- Scripts for the originally submitted manuscript.
