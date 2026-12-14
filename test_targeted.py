"""test_targeted.py -- targeted checks added after an independent audit:
(1) inputs outside the domain must be rejected (status 'domain');
(2) large n with x + b/a close to 1 (the base of the power is rounded, amplified by n);
(3) scale invariance: (b, x) -> (s b, s x) leaves a x / b unchanged.
Usage: python test_targeted.py [seed]"""
import sys, math, random
from mpmath import mp, mpf
import stable_eval as S

def run(seed=1):
    rng = random.Random(seed)
    print("## (1) domain")
    for args in [(10.0, 1.0, 1.0, -6.0, 1), (2.0, 1.0, 0.0, -2.5, 1), (1.0, -1.0, 1.0, 0.5, 1),
                 (1.0, 1.0, -1.0, 0.5, 1), (-1.0, 1.0, 1.0, 0.5, 1), (1.0, 1.0, 1.0, 0.5, 0),
                 (1.0, 1.0, 1.0, float('nan'), 1), (float('inf'), 1.0, 1.0, 0.5, 1), (1.0, 1.0, 1.0, 0.5, 1.5)]:
        print(f"  stable_I{args} -> {S.stable_I(*args)}")
    print("## (2) large n, x + b/a ~ 1")
    N = 20000; worst = 0; wr = 0; nacc = 0; bad = 0; wn = 0; w12 = 0
    for _ in range(N):
        m = rng.choice([1, 2, 3, 4])
        n = rng.choice([1, -1]) * 10**rng.uniform(0, 4.5) if rng.random() < 0.8 else rng.uniform(-(m + 1), 12)
        if n <= -(m + 1): n = -n
        a = 10**rng.uniform(-2, 2)
        base = 1 + rng.choice([-1, 1]) * 10**rng.uniform(-9, -1)     # x + b/a
        f = rng.random()
        x = base * f; b = a * base * (1 - f)
        if x <= 0 or b <= 0: continue
        v, br, est, ok = S.stable_I(x, a, b, n, m)
        if not ok: continue
        e = S.relerr(v, S.ref_I(x, a, b, n, m)); nacc += 1
        worst = max(worst, e); wr = max(wr, e / est); bad += e > est
        if abs(v) >= 1e-280:      # away from the subnormal range
            wn = max(wn, e / (abs(n) + m + 1))
            if abs(n) <= 12: w12 = max(w12, e)
    print(f"  inputs {N}, accepted {nacc}: worst error/estimate {wr:.2f}, above estimate {bad}")
    print(f"  results >= 1e-280: worst error/(|n|+m+1) = {wn/S.EPS64:.2f} eps; worst error for |n| <= 12: {w12/S.EPS64:.1f} eps")
    print(f"  all accepted results (including near-subnormal values): worst error {worst:.1e}")
    print("## (3) scale invariance, m = 1, n = -0.9, a = 3, a x / b in [1e2, 1e5] (200 points)")
    for s in [1.0, 2.0**-40, 1e-12, 1e-100, 2.0**40, 1e12, 1e100]:
        w = 0
        for i in range(200):
            r = 10**(2 + 3 * i / 199)
            b = s; x = r * b / 3.0
            v, br, est, ok = S.stable_I(x, 3.0, b, -0.9, 1)
            w = max(w, S.relerr(v, S.ref_I(x, 3.0, b, -0.9, 1)))
        print(f"  scale {s:.3g}: worst error {w/S.EPS64:.1f} eps")

if __name__ == '__main__':
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
