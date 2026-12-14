"""refs_lib.py -- independent high-precision references for
    I_m(x) = int_0^x t^m (a t + b)^n dt
All inputs are converted exactly from their binary64 values.

  R_beta : b^q a^{-(m+1)} B_w(m+1, -q), w = a x/(a x + b), q = n+m+1,
           mpmath.betainc (unregularized; mpmath evaluates it through its own
           hypergeometric machinery, accepting a negative second parameter)
  R_cf   : stable_eval.ref_I -- closed form with exact exponents, precision raised
           with the cancellation of that form (independent of the series)
  R_quad : tanh-sinh quadrature of
           I = b^n x^{m+1} (1+r)^n/(m+1) int_0^inf e^{-y} [(1 + r e^{-y/(m+1)})/(1+r)]^n dy
           (substitution t = x e^{-y/(m+1)}; independent of every series)
  R_s2mp : second Pfaff series summed in mpmath with precision raised by its own
           cancellation (from test_large_m.py; NOT independent of the series2 branch,
           used only as a cross-check for m > 300)

reference(...) returns (value, tag, agreement) where agreement is the relative
difference between the two independent references used; a reference is
declared reliable only when agreement < AGREE_TOL.
"""
import math
from mpmath import mp, mpf, betainc, quad, exp, log, inf, log10

AGREE_TOL = mpf(10)**-20


def R_beta(x, a, b, n, m, dps=40):
    with mp.workdps(dps):
        X, A, B, N = mpf(x), mpf(a), mpf(b), mpf(n)
        if X == 0:
            return mpf(0)
        if B == 0:
            return A**N * X**(N + m + 1) / (N + m + 1)
        q = N + m + 1
    # w = r/(1+r) must be resolved next to 1: add log10(r) digits
    lr = math.log10(a) + math.log10(x) - math.log10(b)
    with mp.workdps(dps + int(max(0.0, lr)) + 5):
        X, A, B, N = mpf(x), mpf(a), mpf(b), mpf(n)
        q = N + m + 1
        w = A * X / (A * X + B)
        return B**q / A**(m + 1) * betainc(m + 1, -q, 0, w, regularized=False)


def R_quad(x, a, b, n, m, dps=40):
    with mp.workdps(dps):
        X, A, B, N = mpf(x), mpf(a), mpf(b), mpf(n)
        if X == 0:
            return mpf(0)
        if B == 0:
            return A**N * X**(N + m + 1) / (N + m + 1)
        r = A * X / B
        L = log(1 + r)
        f = lambda y: exp(-y + N * (log(1 + r * exp(-y / (m + 1))) - L))
        # breakpoints on the decay scale of the integrand, e^{-y (1 + n w/(m+1))}
        sc = 1 / (1 + abs(N) * r / (1 + r) / (m + 1))
        pts = sorted(set([mpf(0)] + [sc * k for k in (mpf('0.1'), 1, 5, 20, 60)] + [mpf(1), mpf(5), mpf(20), mpf(60)]))
        J = quad(f, pts + [inf])
        return B**N * X**(m + 1) * exp(N * L) / (m + 1) * J


def R_s2mp(x, a, b, n, m, digits=40):
    extra = 0
    while True:
        with mp.workdps(digits + extra + 10):
            X, A, B, N = mpf(x), mpf(a), mpf(b), mpf(n)
            if B == 0:
                return A**N * X**(N + m + 1) / (N + m + 1)
            r = A * X / B
            w = r / (1 + r)
            c = mpf(1); S = mpf(1); Aabs = mpf(1); k = 0
            tol = mpf(10)**(-(digits + extra + 5))
            while True:
                c *= (k - N) / (m + 2 + k) * w
                if c == 0:
                    break
                S += c; Aabs += abs(c); k += 1
                if k > N and abs(c) * w / (1 - w) < tol * abs(S):
                    break
            need = int(log10(Aabs / abs(S))) + 1 if S != 0 else extra + 50
            if need <= extra:
                return +(X**(m + 1) * (A * X + B)**N / (m + 1) * S)
            extra = need + 5


def R_cf(x, a, b, n, m):
    import stable_eval as S
    return S.ref_I(x, a, b, n, m)


def _rel(u, v):
    with mp.workdps(50):
        if u == v:
            return mpf(0)
        if v == 0:
            return mpf(inf)
        return abs((u - v) / v)


def reference(x, a, b, n, m):
    """Two independent references; returns (value, tag, agreement)."""
    if x == 0:
        return mpf(0), 'exact', mpf(0)
    if b == 0:
        with mp.workdps(60):
            return R_beta(x, a, b, n, m, 60), 'exact-monomial', mpf(0)
    if m <= 300:
        cf_digits = 80 + (m + 1) * max(0.0, -math.log10(a * x / b) if a * x / b > 0 else 400)
        if cf_digits < 4000:
            v1 = R_beta(x, a, b, n, m, 45)
            v2 = R_cf(x, a, b, n, m)
            return v1, 'betainc+closedform', _rel(v1, v2)
        v2 = R_beta(x, a, b, n, m, 60)
        v3 = R_quad(x, a, b, n, m, 40)
        return v2, 'betainc+quad', _rel(v3, v2)
    v1 = R_quad(x, a, b, n, m, 40)
    v2 = R_s2mp(x, a, b, n, m)
    return v1, 'quad+series2mp', _rel(v1, v2)
