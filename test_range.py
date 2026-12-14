"""test_range.py -- status of stable_I next to the limits of binary64.
Checks that 'overflow' / 'underflow' are returned only when the exact integral
rounds to infinity / to zero, and that values next to the smallest subnormal,
the smallest normal and the largest finite number are returned.
Reference: stable_eval.ref_I (exact for b = 0); exact value classified against
  2^1024 (1 - 2^-54)  (rounds to inf at or above)  and  2^-1075 (rounds to 0 at or below).
Usage: python test_range.py [seed]"""
import sys, math, random
from mpmath import mp, mpf
import stable_eval as S

TO_INF = mpf(2)**1024 * (1 - mpf(2)**-54)
TO_ZERO = mpf(2)**-1075


def classify(R):
    if R >= TO_INF: return 'inf'
    if R <= TO_ZERO: return 'zero'
    return 'subnormal' if R < mpf(2)**-1022 else 'normal'


def check(x, a, b, n, m, tally):
    v, br, est, ok = S.stable_I(x, a, b, n, m)
    R = S.ref_I(x, a, b, n, m)
    c = classify(R)
    tally['inputs'] += 1
    tally[br] = tally.get(br, 0) + 1
    bad = None
    if br == 'overflow' and c != 'inf': bad = 'FALSE OVERFLOW'
    elif br == 'underflow' and c != 'zero': bad = 'FALSE UNDERFLOW'
    elif c in ('normal', 'subnormal') and br not in ('range',):
        # value returned: it must be within err_est (accepted) or within one subnormal quantum
        with mp.workdps(50):
            e = abs(mpf(v) - R)
        if ok and e > est * R: bad = 'ERROR > ESTIMATE'
        if c == 'subnormal' and e > 2 * mpf(5e-324) and e > est * R: bad = 'SUBNORMAL ERROR'
    elif br == 'range':
        tally['range_dist'] = max(tally.get('range_dist', 0.0),
                                  float(min(abs(R / TO_INF - 1), abs(R / TO_ZERO - 1))))
    if bad:
        tally.setdefault('bad', []).append((bad, x, a, b, n, m, v, br, mp.nstr(R, 10)))


def run(seed=1):
    rng = random.Random(seed)
    tally = {'inputs': 0}
    print("## deterministic cases")
    for args in [(1.0, 1.5e-323, 0.0, 1.0, 1), (1.0, 1e-323, 0.0, 1.0, 1), (2e-108, 1.0, 0.0, 0.0, 2),
                 (1.0, 5e-324, 0.0, 1.0, 1), (8.1e102, 1.0, 0.0, 0.0, 2), (8.2e102, 1.0, 0.0, 0.0, 2),
                 (1e-150, 1e-10, 1e-15, 1.0, 1), (1.0, 1e308, 1e308, 1.0, 1), (1e300, 1e300, 1.0, 0.0, 1)]:
        v, br, est, ok = S.stable_I(*args)
        R = S.ref_I(*args)
        print(f"  stable_I{args} -> {v!r} [{br}, ok={ok}]; exact {mp.nstr(R, 10)} ({classify(R)})")
        check(*args, tally)
    print("## b = 0, a = k * 2^-1074 (k = 1..400), x = 1, n = 1, m = 1 and n = 0.5, m = 2")
    for k in range(1, 401):
        check(1.0, k * 5e-324, 0.0, 1.0, 1, tally); check(1.0, k * 5e-324, 0.0, 0.5, 2, tally)
    print("## random inputs whose integral is within a factor 1e6 of a range limit")
    LN2 = math.log(2.0)
    for i in range(3000):
        m = rng.choice([1, 2, 3, 4]); n = rng.choice([0.0, 0.5, -0.5, 1.0, 3.7, rng.uniform(-m, 20)])
        b = rng.choice([0.0, 10**rng.uniform(-3, 3)]); a = 10**rng.uniform(-3, 3)
        T = rng.choice([1024, -1022, -1074, -1075]) * LN2 + rng.uniform(-14, 14)
        # x from the dominant monomial (a x)^n x^{m+1}/(n+m+1) (b = 0) or b^n x^{m+1}/(m+1) (small x)
        if b == 0:
            lx = (T + math.log(n + m + 1) - n * math.log(a)) / (n + m + 1)
        else:
            lx = (T + math.log(m + 1) - n * math.log(b)) / (m + 1)
            if lx + math.log(a) - math.log(b) > 0:   # a x > b: use the large-x monomial
                lx = (T + math.log(n + m + 1) - n * math.log(a)) / (n + m + 1)
        if not -740 < lx < 709: continue
        check(math.exp(lx), a, b, n, m, tally)
    bad = tally.pop('bad', [])
    print(f"  {tally}")
    print(f"  failures: {len(bad)}")
    for z in bad[:20]: print("   ", z)
    return len(bad)


if __name__ == '__main__':
    sys.exit(1 if run(int(sys.argv[1]) if len(sys.argv) > 1 else 1) else 0)
