"""
stable_eval.py -- evaluation routines for

    I_m(x) = int_0^x t^m (a t + b)^n dt,   a > 0, b >= 0, x >= 0, m >= 1 integer.

Contents
--------
ref_I            high-precision reference from the exact closed form (no quadrature)
I_F1_naive       substitution form, direct subtraction F1(x) - F1(0)      (submitted manuscript)
I_F2_naive       integration-by-parts form                                 (submitted manuscript)
I_factored_m1    factored CAS-style product form for m = 1
series_binomial  small-x binomial series, ORIGINAL stopping rule (last term, cap 400)
alg1_original    Algorithm 1 exactly as in the submitted manuscript (m = 1)
closed_dd        substitution form with divided differences via expm1/log1p + kappa
series_pfaff     positive-term (Pfaff-transformed) series with a tail bound proved in exact arithmetic
stable_I         revised algorithm: condition-number dispatch, error estimate, flag

All "naive" routines take a dtype T (np.float64 or np.float32) and do every
operation in that type, so the same code serves the precision study.
"""
import math
import numbers
import numpy as np
from mpmath import mp, mpf

EPS64 = float(np.finfo(np.float64).eps)
EPS32 = float(np.finfo(np.float32).eps)


# --------------------------------------------------------------------------
# High-precision reference (exact closed form; inputs are the binary values)
# --------------------------------------------------------------------------
def ref_I(x, a, b, n, m=1, dps=None, nshift=0):
    """Reference value. x, a, b, n are converted EXACTLY from their binary
    floating-point values; p_j = n + j + 1 is formed without rounding.
    The closed form loses about (m+1)*log10(b/(a x)) digits to cancellation
    when a x << b, so the default working precision is chosen from the inputs
    (80 digits beyond that loss)."""
    if dps is None or dps < 0:
        dps = 80
        if x > 0 and b > 0:
            lr10 = (math.log(a) + math.log(x) - math.log(b)) / math.log(10.0)
            dps = 80 + int((m + 1) * max(0.0, -lr10))
    elif x > 0 and b > 0:   # never below what the cancellation requires
        lr10 = (math.log(a) + math.log(x) - math.log(b)) / math.log(10.0)
        dps = max(dps, 40 + int((m + 1) * max(0.0, -lr10)))
    with mp.workdps(dps):
        x, a, b, n = mpf(float(x)), mpf(float(a)), mpf(float(b)), mpf(float(n)) + nshift
        if x == 0:
            return mpf(0)
        if b == 0:
            return a**n * x**(n + m + 1) / (n + m + 1)
        u = a * x + b
        s = mpf(0)
        for j in range(m + 1):
            p = n + j + 1
            d = mp.log(u / b) if p == 0 else (u**p - b**p) / p
            s += math.comb(m, j) * (-b)**(m - j) * d
        return s / a**(m + 1)


# --------------------------------------------------------------------------
# Forms of the submitted manuscript (direct evaluation in dtype T)
# --------------------------------------------------------------------------
def _F1(x, a, b, n, m, T):
    u = a * x + b
    if m == 1:  # eq. (2a) verbatim
        return u**(n + T(2)) / (a * a * (n + T(2))) - b * u**(n + T(1)) / (a * a * (n + T(1)))
    s = T(0)
    for j in range(m, -1, -1):  # leading power first, as in eq. (3)
        c = T(math.comb(m, j) * (-1)**(m - j))
        s = s + c * b**T(m - j) * u**(n + T(j + 1)) / (n + T(j + 1))
    return s / a**T(m + 1)


def I_F1_naive(x, a, b, n, m=1, T=np.float64):
    x, a, b, n = T(x), T(a), T(b), T(n)
    return _F1(x, a, b, n, m, T) - _F1(T(0), a, b, n, m, T)


def I_F2_naive(x, a, b, n, m=1, T=np.float64, inner=None):
    """Parts form.  m = 1: antiderivative difference F2(x) - F2(0), eq. (2b).
    m >= 2: T1 - T2 of eq. (4); the inner integral I_{m-1}(x; n+1) is supplied
    correctly rounded to T (argument `inner`, default: from ref_I), so that the
    measured error isolates the final subtraction analysed in Theorem 1."""
    x, a, b, n = T(x), T(a), T(b), T(n)
    if m == 1:
        def F2(z):
            u = a * z + b
            return z * u**(n + T(1)) / (a * (n + T(1))) - u**(n + T(2)) / (a * a * (n + T(1)) * (n + T(2)))
        return F2(x) - F2(T(0))
    u = a * x + b
    T1 = x**T(m) * u**(n + T(1)) / (a * (n + T(1)))
    if inner is None:
        inner = ref_I(x, a, b, n, m - 1, nshift=1)  # exponent n+1 formed exactly
    T2 = T(m) / (a * (n + T(1))) * T(float(inner))
    return T1 - T2


def I_factored_m1(x, a, b, n, T=np.float64):
    """Factored product (what simplify() returns), m = 1."""
    x, a, b, n = T(x), T(a), T(b), T(n)
    c = a * a * (n + T(1)) * (n + T(2))
    F = lambda z: (a * z + b)**(n + T(1)) * ((n + T(1)) * a * z - b) / c
    return F(x) - F(T(0))


def series_binomial(x, a, b, n, m=1, cap=400, eps=EPS64):
    """Binomial series of the submitted manuscript with its ORIGINAL rule: stop when |last term| <
    eps*|partial sum|, cap on k.  Returns (value, k, converged)."""
    r = a * x / b
    q = b**n * x**(m + 1) / (m + 1)
    s = q
    k = 0
    while k < cap:
        q *= (n - k) / (k + 1) * r * (k + m + 1) / (k + m + 2)
        s += q
        k += 1
        if abs(q) < eps * abs(s):
            return s, k, True
    return s, k, False


def alg1_original(x, a, b, n, r0=0.9):
    """Algorithm 1 as submitted (m = 1). Returns the value only (no failure signal)."""
    if b == 0:
        return a**n * x**(n + 2) / (n + 2)
    if a * x <= r0 * b:
        return series_binomial(x, a, b, n, 1)[0]
    return float(I_F1_naive(x, a, b, n, 1))


# --------------------------------------------------------------------------
# Revised scheme
#
# Everything is reduced to dimensionless quantities so that the scales of a,
# b and x cannot cause spurious overflow, underflow or division by zero:
#
#   r = a x / b,   eps = 1/r = b / (a x),   q = n + m + 1 > 0,
#
#   closed form :  I = a^n x^q * Psi(eps),
#       Psi(eps) = int_0^1 s^m (s+eps)^n ds
#                = sum_j (-1)^{m-j} C(m,j) eps^{m-j} (u^{p_j} - eps^{p_j}) / p_j ,
#       u = 1 + eps,  p_j = n + j + 1;
#   series      :  I = b^n x^{m+1} * S(w) / ((m+1)(1+r)^{m+1}),  w = r/(1+r).
#
# The power prefactors are multiplied by _powprod, which avoids intermediate
# over/underflow and falls back to logarithms (with the loss accounted for).
# --------------------------------------------------------------------------
TINY64 = 2.2250738585072014e-308     # smallest positive normal number, 2^-1022
HUGE64 = 1.7976931348623157e308      # largest finite number, (2 - 2^-52) 2^1023
DENORM_MIN = 5e-324                  # smallest positive subnormal number, 2^-1074
LN_HUGE = 709.782712893384           # ln(HUGE64) (rounded down)
LN_ZERO = -745.1332191019412         # ln(2^-1075): positive values at or below 2^-1075 round to 0
CERT_MAX = 1e-6      # ok=True is only granted when err_est <= CERT_MAX
M_SWITCH = 8        # for m > M_SWITCH the second series form is tried before the first


class _Underflow(ArithmeticError):
    """The integral is certainly below 2^-1075, i.e. it rounds to zero."""
    pass


class _RangeUncertain(ArithmeticError):
    """The integral lies within the evaluation uncertainty of a binary64 range
    limit (overflow threshold or rounding-to-zero threshold): it cannot be
    classified as representable or not."""
    pass


def _sub_f(v):
    """Relative error of a positive factor that is a rounded subnormal number."""
    return 0.0 if v >= TINY64 else (math.inf if v == 0.0 else 0.5 * DENORM_MIN / v)


def _sub(v):
    """Relative precision lost if v is in the subnormal range."""
    v = abs(v)
    return 0.0 if v >= TINY64 / EPS64 else (math.inf if v == 0.0 else 5e-324 / v)


def _scaled_ratio(num, d1, d2):
    """num / (d1*d2) without intermediate over/underflow (inf if too large)."""
    d = d1 * d2
    if TINY64 <= d < math.inf:
        v = num / d
        if TINY64 <= v < math.inf:
            return v
    fn, en = math.frexp(num); f1, e1 = math.frexp(d1); f2, e2 = math.frexp(d2)
    try:
        return math.ldexp(fn / (f1 * f2), en - e1 - e2)
    except OverflowError:
        return math.inf


def _powprod(pairs, D):
    """D * prod(base**e) for positive bases.  Tries every multiplication order
    and accepts one in which all partial products are normal numbers (full
    accuracy).  Otherwise evaluates through logarithms.  Returns (value, loss),
    loss = relative accuracy given up; raises OverflowError / _Underflow when
    the product itself is outside the floating-point range."""
    try:
        fac = [base**e for base, e in pairs] + [D]
    except OverflowError:
        fac = None
    if fac is not None:
        v = 1.0                         # fast path: natural order
        for f in fac:
            v *= f
            if not (TINY64 <= abs(f) < math.inf and TINY64 <= abs(v) < math.inf):
                break
        else:
            return v, 0.0
        if all(TINY64 <= abs(f) < math.inf for f in fac):
            k = len(fac)
            mid = sorted(range(k), key=lambda i: fac[i])
            orders = [[i] + [j for j in range(k) if j != i] for i in range(1, k)] + [mid, mid[::-1]]
            orders.append([mid[i // 2] if i % 2 == 0 else mid[-(i // 2) - 1] for i in range(k)])
            for od in orders:
                v = 1.0
                for i in od:
                    v *= fac[i]
                    if not (TINY64 <= abs(v) < math.inf):
                        break
                else:
                    return v, 0.0
    # Split route: prod(base**e) = P**(2**k) with P = prod(base**(e/2**k)).
    # Halving the exponents is exact, so P is as accurate as a direct product;
    # the 2**k multiplications cost about 4*2**k eps, far less than logarithms.
    if math.isfinite(D) and abs(D) >= TINY64:
        for k in (1, 2, 3, 4, 5):
            N = 2**k
            try:
                P = 1.0
                for base, e in pairs:
                    f = base**(e / N)
                    P *= f
                    if not (TINY64 <= f < math.inf and TINY64 <= P < math.inf):
                        P = None
                        break
            except OverflowError:
                P = None
            if P is None:
                continue
            v = D
            for _ in range(N):          # D*P^j is monotone in j: no spurious excursion
                v *= P
            if TINY64 <= abs(v) < math.inf:
                return v, 4 * N * EPS64
            break                       # the product itself is out of (normal) range
    # Scaled route: every factor is finite and nonzero, but a partial product or
    # the result leaves the normal range.  Multiply the significands and add the
    # exponents (frexp/ldexp), so that the only rounding to a subnormal result
    # (or to infinity) is the single final one.  Not used when a factor is an
    # inexact subnormal number: its own rounding error would dominate.
    if fac is not None and all(0.0 < abs(f) < math.inf for f in fac):
        inexact_sub = any(abs(f) < TINY64 and not e == 1.0 for f, (_, e) in zip(fac, pairs)) or abs(D) < TINY64
        if not inexact_sub:
            mant, ex = 1.0, 0
            for f in fac:
                fm, fe = math.frexp(f)
                mant, e2 = math.frexp(mant * fm)
                ex += fe + e2
            try:
                v = math.ldexp(mant, ex)
            except OverflowError:
                v = math.inf
            dl = (len(fac) + 1) * EPS64           # relative error of mant*2^ex
            if 0.0 < abs(v) < math.inf:
                return v, dl + _sub(v)
            if v == 0.0:
                # V = mant 2^ex <= 2^-1075 = threshold of rounding to zero; V = mant 2^s 2^-1075
                s = ex + 1075
                if s >= -1 and math.ldexp(abs(mant), s) * (1 + dl) > 1.0:
                    raise _RangeUncertain   # the exact value may lie above 2^-1075
                raise _Underflow
            # v = inf: V >= 2^1024 (1 - 2^-54), the threshold of rounding to infinity
            s = ex - 1024
            if s <= 1 and math.ldexp(abs(mant), s) * (1 - dl) < 1.0 - 2.0**-54:
                raise _RangeUncertain       # the exact value may lie below the threshold
            raise OverflowError
    # Logarithmic route.  lg carries an absolute error of about `loss` (which is
    # also the relative error of exp(lg)); the result is classified as out of
    # range only when it is out of range for every value within that uncertainty.
    lg = math.fsum(e * math.log(base) for base, e in pairs) + math.log(D)
    loss = 2 * (math.fsum(abs(e * math.log(base)) for base, e in pairs) + abs(math.log(D)) + 1) * EPS64
    if lg - loss > LN_HUGE:
        raise OverflowError
    if lg + loss < LN_ZERO:
        raise _Underflow
    try:
        val = math.exp(lg)
    except OverflowError:
        raise _RangeUncertain
    if val == 0.0 or val == math.inf or lg + loss > LN_HUGE or lg - loss < LN_ZERO:
        raise _RangeUncertain
    return val, loss + _sub(val)


def _psi(eps_, r, lr, n, m):
    """Psi(eps)/u^q, u = 1 + eps, as a sum of m+1 divided-difference terms in
    t = eps/u = b/(a x + b) in (0,1):
        p > 0 :  T = c t^{m-j} (1 - t^p) / p          (via expm1(p ln t))
        p = 0 :  T = c t^{m-j} (-ln t)
        p < 0 :  T = c t^{q} (t^{-p} - 1) / p         (t^{m-j} t^{p} = t^{q})
    (for p < 0, t^{m-j} (1 - t^p)/p = t^{q} (t^{-p} - 1)/p; the denominator is
    p, not -p: both sides are positive).
    Bounds: t^{m-j} <= 1, and for q > 0 also t^{q} <= 1.  The quotients
    (1 - t^p)/p (p > 0) and (t^{-p} - 1)/p (p < 0) are not bounded factor by
    factor (1/|p| is unbounded as p -> 0), but each quotient lies in
    (0, min(1/|p|, |ln t|)] and tends to |ln t| as p -> 0.  Hence for q > 0 no
    term can overflow; a term can only underflow, and then it is negligible
    against the leading term (j = m), which is of order min(1/q, |ln t|).
    For q <= 0 (b > 0, -(m+2) < n <= -(m+1)) t^{q} >= 1 may overflow; the
    caller then skips the closed form (OverflowError).
    Returns (S, A, extra): the sum, the sum of absolute values, and an
    absolute error allowance for quantities formed through logarithms."""
    q = n + m + 1
    u = 1.0 + eps_
    if math.isfinite(r):
        Lam = -math.log1p(r)            # ln t = -ln(1+r), accurate (also for subnormal r)
        lam_err = 0.0
    else:                               # r overflowed: t = eps is ~0 (maybe subnormal)
        Lam = -lr
        lam_err = 4 * EPS64 * (abs(lr) + 1)
    t = eps_ / u
    exact_t = t >= TINY64
    extra = 0.0
    terms = []
    tq = None
    for j in range(m + 1):
        p = n + j + 1
        c = float(math.comb(m, j)) * (-1)**(m - j)   # OverflowError for huge m: caller skips the form
        if p >= 0.0:
            if m == j:
                pre, pre_err = 1.0, 0.0
            elif exact_t:
                pre, pre_err = t**(m - j), 0.0
            else:
                pre, pre_err = math.exp((m - j) * Lam), (m - j) * (abs(Lam) * 2 * EPS64 + lam_err)
            T = c * pre * (-Lam if p == 0.0 else -math.expm1(p * Lam) / p)
            extra += abs(T) * (pre_err + (abs(p) * lam_err if p else lam_err / max(abs(Lam), 1.0)))
        else:
            if tq is None:
                tq, tq_err = (t**q, 0.0) if exact_t else (math.exp(q * Lam), q * (abs(Lam) * 2 * EPS64 + lam_err))
            T = c * tq * math.expm1(-p * Lam) / p
            extra += abs(T) * (tq_err + abs(p) * lam_err)
        terms.append(T)
    return math.fsum(terms), math.fsum(abs(v) for v in terms), extra


def _closed_pairs(x, a, eps_, n, m):
    """Prefactor a^n (x u)^q of the closed form, u = 1 + eps, written as
    a^n (x u)^n (x u)^(m+1): the exponents n and m+1 are exact data, whereas
    q = n + m + 1 is in general rounded, and a rounded exponent perturbs the
    power by |q ln(x u)| eps/2, which is not scale invariant."""
    u = 1.0 + eps_
    xu = x * u
    if math.isfinite(xu) and xu >= TINY64:
        try:
            an = a**n
        except OverflowError:
            an = math.inf
        if not (TINY64 <= an < math.inf):
            # a^n alone is out of range (extreme a): use a^n (x u)^n = (a x + b)^n
            w = a * xu
            if math.isfinite(w) and w >= TINY64:
                return [(w, n), (xu, m + 1)]
        return [(a, n), (xu, n), (xu, m + 1)]
    return [(a, n), (x, n), (u, n), (x, m + 1), (u, m + 1)]


def _series_sum(r, n, m, tol=EPS64 / 4, cap=2000):
    """S(w) = sum_k (m+2+n)_k (m+1)_k / ((m+2)_k k!) w^k,  w = r/(1+r).
    Positive terms for n > -(m+2).  For all j >= k the term ratio is at most
    rho_k = w*max((m+2+n+k)/(k+1), 1); once rho_k < 1 the neglected tail is
    <= t_k rho_k/(1-rho_k), and the loop stops only on that bound.
    t_k carries a relative error <= 2k eps (k recurrence steps), so the sum
    carries <= 2*kbar*eps, kbar = sum(k t_k)/sum(t_k).
    Returns (S, terms_used, converged, kbar)."""
    w = r / (1.0 + r)
    c = m + 2 + n
    t = 1.0
    acc = [t]
    k = 0
    S = 1.0
    while True:
        rho = w * max((c + k) / (k + 1), 1.0)
        if rho < 1.0 and t * rho / (1.0 - rho) <= tol * S:
            ok = True
            break
        if k >= cap or not math.isfinite(t):
            ok = False
            break
        t *= (c + k) * (m + 1 + k) / ((m + 2 + k) * (k + 1)) * w
        if t == 0.0:  # series terminates (c + k = 0) or the terms have underflowed
            ok = True
            break
        acc.append(t)
        S += t
        k += 1
    try:
        S = math.fsum(acc)
        kbar = math.fsum(i * v for i, v in enumerate(acc)) / S
    except OverflowError:               # terms too large to sum (huge n): unusable
        return math.inf, k + 1, False, 0.0
    if not math.isfinite(S):
        return math.inf, k + 1, False, 0.0
    return S, k + 1, ok, kbar


def _series2_sum(r, n, m, tol=EPS64 / 4, cap=2000):
    """Second Pfaff form: I = x^{m+1} (a x + b)^n / (m+1) * S2(w),
        S2(w) = sum_k c_k,  c_0 = 1,  c_{k+1}/c_k = (k - n)/(m + 2 + k) * w.
    For n < 0 the terms are positive and decrease at least like w^k; for large
    m they decrease like k!/(m+2)_k, so a few terms suffice.  For n > 0 the
    first ceil(n) terms alternate in sign, and the condition number
    kappa_s = sum|c_k| / |sum c_k| is returned so that the caller can reject
    the sum.  For all j >= k, |c_{j+1}/c_j| <= rho_k = w*max(|k-n|/(m+2+k), 1)
    (n > -(m+2)), so once rho_k < 1 the tail is <= |c_k| rho_k/(1-rho_k).
    Returns (S, terms_used, converged, kbar, kappa_s)."""
    w = r / (1.0 + r)
    c = 1.0
    acc = [c]
    k = 0
    S = 1.0
    while True:
        rho = w * max(abs(k - n) / (m + 2 + k), 1.0)
        if rho < 1.0 and abs(c) * rho / (1.0 - rho) <= tol * abs(S):
            ok = True
            break
        if k >= cap or not math.isfinite(c):
            ok = False
            break
        c *= (k - n) / (m + 2 + k) * w
        if c == 0.0:    # terminating sum (n a non-negative integer) or underflow
            ok = True
            break
        acc.append(c)
        S += c
        k += 1
    try:
        S = math.fsum(acc)
        A = math.fsum(abs(v) for v in acc)
        kbar = math.fsum(i * abs(v) for i, v in enumerate(acc)) / A
    except (OverflowError, ValueError):     # terms too large to sum (huge n): unusable
        return math.nan, k, False, 0.0, math.inf
    if not (math.isfinite(A) and math.isfinite(kbar) and S > 0.0):
        return math.nan, k, False, 0.0, math.inf
    return S, k, ok, kbar, A / S


def closed_dd(x, a, b, n, m=1):
    """Substitution form with divided differences: I = a^n x^q Psi(b/(a x)).
    Returns (value, kappa, loss): kappa = sum|terms|/|sum| is the expression
    condition number of the (m+1)-term sum, loss the relative accuracy given
    up to range handling (0 for ordinary inputs).  Raises OverflowError when
    the form is not usable (a x / b so small that b/(a x) overflows) or I
    overflows, _Underflow when I underflows."""
    eps_ = _scaled_ratio(b, a, x)
    r = _r_of(x, a, b)
    lr = 0.0 if math.isfinite(r) else math.log(a) + math.log(x) - math.log(b)
    if not math.isfinite(eps_):
        raise OverflowError
    S, A, extra = _psi(eps_, r, lr, n, m)
    if S <= 0.0:
        return 0.0, math.inf, math.inf
    val, loss = _powprod(_closed_pairs(x, a, eps_, n, m), S)
    return val, A / S, loss + extra / S


def _r_of(x, a, b):
    """r = a x / b without intermediate over/underflow (inf if too large)."""
    ax = a * x
    if TINY64 <= ax < math.inf:
        v = ax / b
        if TINY64 <= v < math.inf:
            return v
    fa, ea = math.frexp(a); fx, ex = math.frexp(x); fb, eb = math.frexp(b)
    try:
        return math.ldexp(fa * fx / fb, ea + ex - eb)
    except OverflowError:
        return math.inf


def series_pfaff(x, a, b, n, m=1, tol=EPS64 / 4, cap=2000):
    """Positive-term series (Pfaff transformation of 2F1(-n, m+1; m+2; -r)):

        I_m(x) = b^n x^{m+1} / ((m+1)(1+r)^{m+1}) * S(w),   w = r/(1+r),

    convergent for every x > 0, no cancellation for n > -(m+2).
    Returns (value, terms_used, converged, kbar, loss); see _series_sum."""
    r = _r_of(x, a, b)
    if not math.isfinite(r) or r > 1e30:
        return math.nan, 0, False, 0.0, math.inf
    S, k, ok, kbar = _series_sum(r, n, m, tol, cap)
    if not math.isfinite(S):
        return math.nan, k, False, kbar, math.inf
    try:
        val, loss = _powprod([(b, n), (x, m + 1)], S / ((m + 1) * (1.0 + r)**(m + 1)))
    except (OverflowError, _Underflow):
        return math.nan, k, False, kbar, math.inf
    return val, k, ok, kbar, loss


def stable_I(x, a, b, n, m=1, kappa_max=8.0, cap=2000):
    """Revised evaluation scheme.

    Returns (value, branch, err_est, ok):
      branch  'zero' | 'monomial' | 'closed' | 'series' | 'series2' |
              'closed-fallback' |
              'overflow' | 'underflow' | 'range' | 'domain'
      err_est a-priori relative-error estimate (units: 1, not eps)
      ok      True: result accepted, err_est <= CERT_MAX (1e-6). err_est is an
              empirically validated estimate, not a proved bound.
              False: the value is not accepted (estimate above CERT_MAX,
              e.g. result in the subnormal range, or integral outside the
              floating-point range).
      If err_est would be 1 or larger (an estimated relative error of 100% or
      more) for a normal result, the value is nan and err_est is inf: such a
      value has no significant digit and can be wrong by many orders of
      magnitude, and the computed condition number behind the estimate is then
      itself unreliable.  Subnormal results are returned with their estimate.
      'closed-fallback' means the series did not converge within `cap` terms
      and the closed form was returned with its larger estimate (an empirically validated model, like every err_est).

    Three domains are distinguished.
    * Mathematical domain of the integral: a > 0, b >= 0, x >= 0, integer
      m >= 1; for b > 0 every real n (finite x); for b = 0, n > -(m+1).
    * Domain of this implementation: a > 0, b >= 0, x >= 0 (any finite binary64
      values, including subnormal b and a x / b beyond the floating-point
      range), integer m >= 1, real n > -(m+1) (the domain of Theorem 1), the
      logarithmic cases n = -1, ..., -m included when b > 0; in addition
      -(m+2) < n <= -(m+1) when b > 0 (see below).  Other inputs return
      'domain' (value nan): non-finite data, a <= 0, b < 0, x < 0, m not an
      integer >= 1, n <= -(m+2), or b = 0 with n <= -(m+1) (divergent integral).
    * Experimentally validated domain: the ranges of the tests in the paper
      (stress_test.py, test_targeted.py, test_large_m.py, test_range.py).
      err_est is a model validated there, not a proved bound.
    Status of out-of-range results:
      'overflow'  : the integral exceeds the largest finite number (it rounds
                    to infinity) for every value within the evaluation
                    uncertainty; value inf.
      'underflow' : the integral is below 2^-1075 (it rounds to zero) for every
                    value within the evaluation uncertainty; value 0.
      'range'     : the integral lies within the evaluation uncertainty of one
                    of these thresholds, or no route could bound it; value
                    nan, inf or 0, not accepted.
    The status is decided from the final product, never from the failure of an
    intermediate quantity alone.
    Results in the subnormal range are returned (ok=False unless their
    precision loss is below CERT_MAX).
    For -(m+2) < n < -(m+1) the integral converges as x -> infinity (for
    n = -(m+1) it grows like ln x).  In this band the scheme still works for
    moderate a x / b, but at large a x / b the closed form has a persistent
    kappa > 1 and the series converge slowly; the routine then returns the
    closed form ('closed-fallback') with its err_est.
    """
    bad = (math.nan, 'domain', math.inf, False)
    try:
        x, a, b, n = float(x), float(a), float(b), float(n)
    except (TypeError, ValueError):
        return bad
    if type(m) is not int:      # also accept other integral types (e.g. numpy.int64), not bool
        if not (isinstance(m, numbers.Integral) and not isinstance(m, bool)):
            return bad
        m = int(m)
    if m < 1:
        return bad
    if not (math.isfinite(x) and math.isfinite(a) and math.isfinite(b) and math.isfinite(n)):
        return bad
    if not (a > 0.0 and b >= 0.0 and x >= 0.0):
        return bad
    # b = 0: the integral diverges at 0 unless n > -(m+1).  b > 0: the series and
    # their remainder bounds require n > -(m+2).
    if n <= -(m + 1) and (b == 0.0 or n <= -(m + 2)):
        return bad
    if x == 0.0:
        return 0.0, 'zero', 0.0, True
    try:
        val, branch, est, ok = _stable_core(x, a, b, n, m, kappa_max, cap)
    except OverflowError:
        return math.inf, 'overflow', math.inf, False
    except _Underflow:
        return 0.0, 'underflow', math.inf, False
    except _RangeUncertain:
        return math.nan, 'range', math.inf, False
    if not (val > 0.0 and math.isfinite(val)):     # not expected; never accepted
        return val, 'range', math.inf, False
    if not est < 1.0 and val >= TINY64:
        # an estimated relative error of 100% or more for a normal result: the
        # computed value has no significant digit (it can be wrong by many orders
        # of magnitude), so no value is returned.  Subnormal results are exempt:
        # there a large estimate reflects the spacing of the subnormal numbers,
        # and the value is still returned (not accepted).
        return math.nan, branch, math.inf, False
    return val, branch, est, ok and est <= CERT_MAX


def _stable_core(x, a, b, n, m, kappa_max, cap):
    q = n + m + 1
    lx = math.log(x)
    if b == 0.0:
        val, loss = _powprod([(a, n), (x, n), (x, m + 1)], 1.0 / q)
        return val, 'monomial', 6 * EPS64 + loss, True
    r = _r_of(x, a, b)
    eps_ = _scaled_ratio(b, a, x)
    # ln r is needed only when r itself is not representable
    lr = 0.0 if math.isfinite(r) else math.log(a) + lx - math.log(b)
    closed = None
    # the closed form has kappa ~ (1 + 2/r)^m; where that exceeds e^40 its sum is
    # rounding noise (and its binomials may not be representable), so it is skipped
    usable = math.isfinite(eps_) and (r > 0.0 and m * math.log1p(2.0 / r) <= 40.0 or not math.isfinite(r))
    try:
        psi = _psi(eps_, r, lr, n, m) if usable else None
    except OverflowError:
        psi = None
    if psi is not None and psi[0] > 0.0:
        S, A, extra = psi
        kappa = A / S
        # the bases x u = x + b/a and a x u = a x + b carry up to about 2 eps of
        # rounding (a x, b/(a x), 1 + eps, products), amplified by the exponents
        # n and m+1; 4 eps for the powers themselves
        data = 2 * (abs(n) + m + 1) + 4
        est_c = (4 * kappa + data) * EPS64 + extra / S
        if kappa <= kappa_max:
            # S is accurate, so an out-of-range product means I itself is out of range
            val, loss = _powprod(_closed_pairs(x, a, eps_, n, m), S)
            return val, 'closed', est_c + loss, True
        try:        # kept only as a fallback; with large kappa S may be mostly rounding noise
            val, loss = _powprod(_closed_pairs(x, a, eps_, n, m), S)
            closed = (val, est_c + loss)
        except (OverflowError, _Underflow):
            closed = None
    if math.isfinite(r) and r <= 1e30:
        def first():
            S, k, ok, kbar = _series_sum(r, n, m, cap=cap)
            if not ok:
                return None
            try:
                den = (m + 1) * (1.0 + r)**(m + 1)
            except OverflowError:
                den = math.inf
            if math.isfinite(den) and S / den >= TINY64:
                val, loss = _powprod([(b, n), (x, m + 1)], S / den)
            else:       # (1+r)^(m+1) out of range for large m: keep it inside the product
                val, loss = _powprod([(b, n), (x, m + 1), (1.0 + r, -(m + 1))], S / (m + 1))
            # (m+1) eps: rounding of 1 + r inside (1+r)^(m+1)
            return val, 'series', (8 + 2 * kbar + (m + 1)) * EPS64 + loss, True

        def second():
            S, k, ok, kbar, ks = _series2_sum(r, n, m, cap=cap)
            if not (ok and ks <= kappa_max):
                return None
            val, loss = _powprod([(b, n), (1.0 + r, n), (x, m + 1)], S / (m + 1))
            # |n| eps: rounding of 1 + r inside (1+r)^n
            return val, 'series2', ((8 + 2 * kbar) * ks + abs(n)) * EPS64 + loss, True

        # The first form has positive terms for every n in the domain, but its terms
        # grow up to k ~ q r and its error grows with m; the second form needs few
        # terms for large m but alternates for n > 0.  For m > M_SWITCH the second is
        # tried first; each is the other's backup.
        for route in ((second, first) if m > M_SWITCH else (first, second)):
            out = route()
            if out is not None:
                return out
    if closed is not None:
        # series unavailable: the closed-form value is returned with its larger estimate
        return closed[0], 'closed-fallback', closed[1], True
    # no usable route (e.g. huge n): say whether I is provably out of range, from
    #   x^{m+1} lo^n/q <= I <= x^{m+1} hi^n/(m+1)  (n >= 0: lo = hi = a x + b up to s^n;
    #   n < 0: lo = a x + b, hi = b)
    # ln(a x + b) without forming a x + b, which may overflow: log-sum-exp
    l1, l2 = math.log(a) + lx, math.log(b)
    lu = max(l1, l2) + math.log1p(math.exp(-abs(l1 - l2)))
    if n >= 0:
        lo = (m + 1) * lx + n * lu - math.log(q)
        hi = (m + 1) * lx + n * lu - math.log(m + 1)
    else:
        lo = (m + 1) * lx + n * lu - math.log(m + 1)
        hi = (m + 1) * lx + n * math.log(b) - math.log(m + 1)
    # lo <= ln I <= hi holds exactly (see above); 1e-9 covers the rounding of the logarithms
    if lo > LN_HUGE + 1e-9:
        raise OverflowError
    if hi < LN_ZERO - 1e-9:
        raise _Underflow
    return math.nan, 'range', math.inf, False


def relerr(val, ref):
    return float(abs((mpf(float(val)) - ref) / ref))
