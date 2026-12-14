# stable-antiderivative-eval

Reference implementation and reproducibility package for the manuscript

> P. Encina, *Numerical stability of equivalent closed forms for
> ∫₀ˣ tᵐ(at+b)ⁿ dt: A cancellation predictor and adaptive evaluation scheme*,
> revised version submitted to AIMS Mathematics.

This is version **2.0.0**, the one that corresponds to the revised manuscript.
Versions 1.x reproduce the originally submitted version; see `CHANGELOG.md`.

## Contents

| File | Purpose | Manuscript |
|---|---|---|
| `stable_eval.py` | `stable_I(x, a, b, n, m)`: adaptive evaluation scheme with error estimate and status; also the naive forms, the submitted threshold algorithm and the high-precision reference `ref_I` | Algorithm 1, Sections 4–5 |
| `run_experiments.py` | Experiments E1–E7 → `results.md` | Tables 2–5, Sections 4–5 |
| `extra_numbers.py` | Individual numbers quoted in the text → `extra_numbers.txt` | Sections 1–5 |
| `make_figures.py` | Figures 1–4 → `fig_*.pdf` | Figures 1–4 |
| `test_targeted.py` | Domain checks; large n with x + b/a close to 1; scale invariance → `targeted_results.txt` | Section 5.3 |
| `stress_test.py` | Random extreme inputs, seeds 7, 11, 23 → `stress_results.txt` | Section 5.3 |
| `test_large_m.py` | m up to 10⁵, seed 1 → `large_m_results.txt` | Section 5.3 |
| `test_range.py` | Results next to the binary64 limits → `range_results.txt` | Section 5.3 |
| `audit/audit_suite.py`, `audit/refs_lib.py`, `audit/make_tables.py` | Audit with two independent multiprecision references per input (seeds 101–107) → `audit/out/` | Section 5.3, "Independent references" |
| `cas/cas_output_forms.py`, `cas/sweep_cas_outputs.py` | Computer-algebra outputs quoted in the Introduction | Section 1 |
| `regenerate_all.sh` | Runs everything above except `cas/` and logs versions and run times to `regenerate_log.txt` | — |

The result files and figures in this repository were produced by
`regenerate_all.sh` with the versions listed below.

## Reproducing the results

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
PY=.venv/bin/python ./regenerate_all.sh
```

On an Intel Core i9-10900K the full run takes about three and a half minutes:
about 2.5 for the experiments and tests, and one for the audit suites. Every
random test uses a fixed seed.

The computer-algebra scripts need SymPy, which declares `mpmath<1.4`, so they
use a separate environment:

```bash
python3 -m venv .venv-cas
.venv-cas/bin/pip install -r cas/requirements-cas.txt
.venv-cas/bin/python cas/cas_output_forms.py
.venv-cas/bin/python cas/sweep_cas_outputs.py
```

The Mathematica / Wolfram|Alpha output quoted in the manuscript was checked
manually, as recorded in the header of `cas/cas_output_forms.py`; it is not
produced by a script.

## Environment used for the published results

Python 3.13.5, NumPy 2.5.5, mpmath 1.4.1, SciPy 1.18.1, Matplotlib 3.11.2,
Linux x86-64 with glibc 2.41. The CAS scripts used SymPy 1.14.0.

**What depends on the platform:**
- **Timings** (Table 5) vary by a few percent between runs and more between
  machines. Only the relative cost is meaningful.
- **Float64 error statistics of the naive forms** depend on the platform's
  `pow` and can differ in the last digits. For example, the ratio for m = 1,
  n = −0.99 in Table 3 was 119.7 on an earlier platform and is 122.9 on the
  one above.
- **Accuracy results of `stable_I`, references and figures** were reproduced
  bit for bit on the platform above, from a fresh environment installed with
  `requirements.txt`.

## Using `stable_I`

```python
from stable_eval import stable_I
value, branch, err_est, ok = stable_I(x, a, b, n, m)
```

- **Domain:** `a > 0`, `b >= 0`, `x >= 0`, integer `m >= 1`, real `n > -(m+1)`
  (also `-(m+2) < n <= -(m+1)` when `b > 0`). Other inputs return the status
  `'domain'`.
- **`err_est`:** an a priori relative-error estimate. It is an empirically
  validated model, not a proved bound.
- **`ok`:** `ok=True` means only that `err_est <= 1e-6`.
- **Statuses:** `overflow`, `underflow` and `range` report results outside, or
  within the evaluation uncertainty of, the binary64 range.
- **No value:** a normal result with `err_est >= 1` is returned without a
  value (`nan`, `inf`).

See the docstring of `stable_I` for details.

## License and citation

MIT License (see `LICENSE`). Citation metadata are in `CITATION.cff`. The
archived versions are on Zenodo:
[10.5281/zenodo.21313888](https://doi.org/10.5281/zenodo.21313888) (concept
DOI; each release has its own version DOI).
