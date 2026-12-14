"""test_large_m.py -- audit of stable_I for large m against an independent reference:
I = x^{m+1}(a x+b)^n/(m+1) * 2F1(-n, 1; m+2; w) summed in mpmath with 40 correct digits."""
import sys, math, random
from mpmath import mp, mpf, log10
import stable_eval as S
mp.dps = 40
TO_INF = mpf(2)**1024 * (1 - mpf(2)**-54); TO_ZERO = mpf(2)**-1075
def ref(x, a, b, n, m, digits=40):
    """mpmath evaluation of the second Pfaff form with the working precision raised by
    the measured cancellation; cross-checked against the closed-form reference
    stable_eval.ref_I in check_reference()."""
    extra = 0
    while True:
        mp.dps = digits + extra + 10
        X, A_, B, N = mpf(x), mpf(a), mpf(b), mpf(n)
        r = A_ * X / B
        w = r / (1 + r)
        c = mpf(1); Ssum = mpf(1); Aabs = mpf(1); k = 0
        tol = mpf(10)**(-(digits + extra + 5))
        while True:
            c *= (k - N) / (m + 2 + k) * w
            if c == 0: break
            Ssum += c; Aabs += abs(c); k += 1
            if k > N and abs(c) * w / (1 - w) < tol * abs(Ssum): break
        need = int(log10(Aabs / abs(Ssum))) + 1 if Ssum != 0 else extra + 50
        if need <= extra:
            v = X**(m + 1) * (A_ * X + B)**N / (m + 1) * Ssum
            mp.dps = 40
            return +v
        extra = need + 5

def check_reference(seed=5, N=60):
    rng = random.Random(seed); mx = 0
    for i in range(N):
        m = rng.choice([5, 16, 40, 100, 300]); n = rng.uniform(-(m + 1), 30)
        r = 10**rng.uniform(-3, 3); a = 3.0; b = 2.0; x = r * b / a
        d = int(80 + m * math.log10(1 + 2 / r) + (m + 1) * abs(math.log10(r))) + 50
        R1 = S.ref_I(x, a, b, n, m, dps=d)
        R2 = ref(x, a, b, n, m)
        mx = max(mx, float(abs((R1 - R2) / R1)))
    return mx

if __name__ == '__main__':
    print(f"reference check against closed form: max disagreement {check_reference():.1e}")
    print("m     n      result            branch    err/eps   est/eps")
    for m in [1, 2, 4, 1000, 2000, 10**5]:
        v, br, est, ok = S.stable_I(1.0, 1.0, 1.0, -0.9, m)
        R = ref(1.0, 1.0, 1.0, -0.9, m)
        print(f"{m:<6d}-0.9  {v:.12e} {br:9s} {float(abs((mpf(v)-R)/R))/S.EPS64:7.2f} {est/S.EPS64:9.1f}")
    rng = random.Random(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
    N = 1500; worst = 0; worst12 = 0; n12 = 0; nacc = 0; perm = {}; wr = 0; cnt = {}; bad = []; notacc = 0; errs = []
    for i in range(N):
        m = rng.choice([5, 8, 16, 40, 100, 300, 1000, 3000, 20000])
        u = rng.random()
        n = rng.uniform(-(m + 1), 0) if u < .35 else rng.uniform(-3, 12) if u < .8 else rng.uniform(0, m)
        if n <= -(m + 1): n = -m - 0.5
        a = 10**rng.uniform(-1, 1); b = 10**rng.uniform(-1, 1)
        r = 10**rng.uniform(-2, 3); x = r * b / a
        try:
            v, br, est, ok = S.stable_I(x, a, b, n, m)
        except Exception as e:
            bad.append(('EXC', repr(e), x, a, b, n, m)); continue
        cnt[br] = cnt.get(br, 0) + 1
        R = ref(x, a, b, n, m)
        inrange = mpf(10)**-280 < R < mpf(10)**300
        if br in ('overflow', 'underflow', 'range'):
            # false status: exact value does not round to inf (overflow) / to 0 (underflow)
            if (br == 'overflow' and R < TO_INF) or (br == 'underflow' and R > TO_ZERO):
                bad.append(('FALSE ' + br.upper(), x, a, b, n, m))
            continue
        if not ok:
            notacc += inrange
            continue
        e = float(abs((mpf(v) - R) / R)); errs.append(e)
        worst = max(worst, e); wr = max(wr, e / est); nacc += 1
        if n <= 12: worst12 = max(worst12, e); n12 += 1
        w0 = perm.get(m, (0, 0, ''))
        perm[m] = (max(w0[0], e), w0[1] + 1, br if e >= w0[0] else w0[2])
        if e > est: bad.append(('ERR>EST', e / S.EPS64, est / S.EPS64, br, x, a, b, n, m))
    print(f"inputs {N}; branches {cnt}")
    print(f"accepted: {nacc}; worst error {worst/S.EPS64:.1f} eps, worst error/estimate {wr:.2f}")
    print(f"accepted with n <= 12: {n12}; worst error {worst12/S.EPS64:.1f} eps")
    for mm in sorted(perm):
        print(f"  m = {mm}: {perm[mm][1]} accepted, worst error {perm[mm][0]/S.EPS64:.1f} eps ({perm[mm][2]})")
    errs.sort()
    print(f"accepted errors: median {errs[len(errs)//2]/S.EPS64:.3g} eps, 95th percentile {errs[int(0.95*(len(errs)-1))]/S.EPS64:.3g} eps")
    print(f"not accepted although in range: {notacc}; failures (error > estimate, false overflow/underflow): {len(bad)}")
    for z in bad[:15]: print(z)
