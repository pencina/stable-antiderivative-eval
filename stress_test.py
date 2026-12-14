"""stress_test.py -- extreme-input audit of stable_I (accepted results only).
Checks, for inputs in the domain n > -(m+1): no exception; every result with
ok=True has error <= err_est; counts flagged results whose exact value is
comfortably representable.  Also probes extreme a (tiny/huge) and subnormal b.
Since R5 it also counts false 'overflow' / 'underflow' statuses (exact value
not rounding to inf / 0) and 'range' statuses, and reports the median and
95th percentile of the accepted errors.  Seeds used in the paper: 7, 11, 23."""
import random, math, sys
from stable_eval import *
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 7     # the paper uses seeds 7, 11 and 23
random.seed(SEED)
w12 = 0.0; wn = 0.0
TO_INF = mpf(2)**1024 * (1 - mpf(2)**-54); TO_ZERO = mpf(2)**-1075
false_of = []; false_uf = []; errs = []
N = 0; worst = 0.0; wr = 0.0; bad = []; br = {}; exc = 0; flagged = {}; big = 0
for _ in range(30000):
    m = random.choice([1, 2, 3, 4])
    t = random.random()
    if t < 0.35: n = -random.choice(range(1, m + 1)) + random.choice([-1, 0, 1]) * 2.0**-random.randint(4, 52)
    elif t < 0.6: n = random.uniform(-(m + 1), 5)
    else: n = 10**random.uniform(1, 5)
    if n <= -(m + 1): continue
    a = 10**random.uniform(-3, 3) if random.random() < 0.8 else 10**random.uniform(-300, 300)
    b = 10**random.uniform(-323, -20) if random.random() < 0.4 else 10**random.uniform(-3, 3)
    x = b / a * 10**random.uniform(-10, 8) if random.random() < 0.6 else 10**random.uniform(-6, 6)
    if x == 0 or not math.isfinite(x): continue
    try:
        v, bn, est, ok = stable_I(x, a, b, n, m)
    except Exception as e:
        exc += 1; bad.append(('EXCEPTION', repr(e), m, n, a, b, x)); continue
    ref = ref_I(x, a, b, n, m)
    lr = float(mp.log10(ref))
    N += 1; br[bn] = br.get(bn, 0) + 1
    if bn == 'overflow' and ref < TO_INF: false_of.append((m, n, a, b, x))
    if bn == 'underflow' and ref > TO_ZERO: false_uf.append((m, n, a, b, x))
    if not ok:
        if -280 < lr < 300: flagged[bn] = flagged.get(bn, 0) + 1
        continue
    e = relerr(v, ref); errs.append(e)
    worst = max(worst, e); wr = max(wr, e / est); big += e > 100 * EPS64
    if -280 < lr < 300:           # exact value away from the subnormal range
        wn = max(wn, e / (abs(n) + m + 1))
        if n <= 12: w12 = max(w12, e)
    if e > est: bad.append(('ERROR>ESTIMATE', e / EPS64, est / EPS64, m, n, a, b, x, bn))
print(f"seed {SEED}: {N} inputs; branches {br}")
print(f"exceptions: {exc}; accepted results with error > estimate: {sum(z[0]=='ERROR>ESTIMATE' for z in bad)}")
print(f"accepted (estimate <= 1e-6): worst error {worst:.1e} = {worst/EPS64:.3g} eps, worst error/estimate {wr:.2f}, errors > 100 eps: {big}")
print(f"accepted, exact value in [1e-280,1e300]: worst error for n <= 12: {w12/EPS64:.1f} eps; worst error/(|n|+m+1): {wn/EPS64:.2f} eps")
print(f"not accepted although exact value in [1e-280,1e300]: {flagged}")
errs.sort()
print(f"accepted: {len(errs)}; median error {errs[len(errs)//2]/EPS64:.3g} eps, 95th percentile {errs[int(0.95*(len(errs)-1))]/EPS64:.3g} eps")
print(f"false overflow: {len(false_of)}; false underflow: {len(false_uf)}")
for z in (false_of + false_uf)[:5]: print('  false status', z)
for z in bad[:10]: print(z)
