#!/bin/bash
# regenerate_all.sh -- regenerates every result file and figure of the paper, serially
# (serial execution so that the timings of run_experiments.py are not disturbed),
# then the independent-reference audit suites (audit/out/).
# Usage: PY=/path/to/python ./regenerate_all.sh      (default: python3)
set -u
PY=${PY:-python3}
cd "$(dirname "$0")"
run() { out=$1; shift; s=$(date +%s.%N); "$@" > "$out" 2>&1; rc=$?; e=$(date +%s.%N); echo "$out rc=$rc $(echo "$e - $s" | bc) s" >> regenerate_log.txt; }
: > regenerate_log.txt
$PY -c "import sys, platform, numpy, mpmath, scipy, matplotlib; print('Python', sys.version.split()[0], '| NumPy', numpy.__version__, '| mpmath', mpmath.__version__, '| SciPy', scipy.__version__, '| Matplotlib', matplotlib.__version__, '|', platform.platform())" >> regenerate_log.txt
run results.md $PY run_experiments.py
run extra_numbers.txt $PY extra_numbers.py
run make_figures_log.txt $PY make_figures.py
run targeted_results.txt $PY test_targeted.py
run stress_results.txt bash -c "$PY stress_test.py 7; $PY stress_test.py 11; $PY stress_test.py 23"
run large_m_results.txt $PY test_large_m.py
run range_results.txt $PY test_range.py
mkdir -p audit/out
for s in m_sweep n0_b0_x0 log_adjacent range_limits extreme_scales transitions kappa_max cap; do
  run audit/out/$s.log $PY audit/audit_suite.py . audit/out/$s $s
done
run audit/out/make_tables.log $PY audit/make_tables.py
echo DONE >> regenerate_log.txt
