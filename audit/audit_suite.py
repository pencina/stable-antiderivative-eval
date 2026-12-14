"""audit_suite.py STABLE_EVAL_DIR OUT_PREFIX [suite ...]
Independent audit of stable_eval.stable_I against refs_lib.reference
(two independent multiprecision references per input; see refs_lib.py).

For every suite it reports: inputs examined, accepted, exceptions, accepted
errors above the estimate, maximum relative error, maximum error/estimate,
median and 95th percentile of the error, false overflow / underflow,
results rejected although the exact value is a normal binary64 number,
'range' (uncertain) statuses, branch distribution, unreliable references and
run time; normal and subnormal exact values are reported separately.
Seeds are fixed (listed in each suite)."""
import sys, os, math, time, random, json, statistics
STABLE_DIR = os.path.abspath(sys.argv[1])
sys.path.insert(0, STABLE_DIR)
sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
import stable_eval as S
from mpmath import mp, mpf
from refs_lib import reference, AGREE_TOL

EPS = 2.0**-52
TINY = 2.0**-1022
TO_INF = mpf(2)**1024 * (1 - mpf(2)**-54)     # exact values >= this round to inf
TO_ZERO = mpf(2)**-1075                         # exact values <= this round to 0


class Stats:
    def __init__(self, name):
        self.name = name; self.N = 0; self.acc = 0; self.exc = []; self.above = []
        self.err = {'normal': [], 'subnormal': []}; self.ratio = []; self.false_of = []; self.false_uf = []
        self.rej_in_range = []; self.uncertain = []; self.branches = {}; self.unreliable = 0; self.t0 = time.time()
        self.worst = None; self.extra = {}

    def add(self, args, kw=None, ref=None):
        kw = kw or {}
        self.N += 1
        try:
            v, br, est, ok = S.stable_I(*args, **kw)
        except Exception as e:
            self.exc.append((repr(e), args, kw)); return None
        self.branches[br] = self.branches.get(br, 0) + 1
        if ref is None:
            R, tag, ag = reference(*args)
        else:
            R, tag, ag = ref
        if ag > AGREE_TOL:
            self.unreliable += 1; return None
        if R == 0:
            cls = 'zero'
        elif R >= TO_INF:
            cls = 'inf'
        elif R <= TO_ZERO:
            cls = 'zero'
        elif R < TINY:
            cls = 'subnormal'
        else:
            cls = 'normal'
        if br == 'overflow' and cls != 'inf':
            self.false_of.append((args, kw, mp.nstr(R, 8)))
        if br == 'underflow' and cls != 'zero':
            self.false_uf.append((args, kw, mp.nstr(R, 8)))
        if br == 'range':
            self.uncertain.append((args, kw, mp.nstr(R, 8)))
        if cls in ('inf', 'zero') and R != 0:
            return br
        if R == 0:
            if v != 0.0:
                self.exc.append(('nonzero for zero integral', args, kw))
            return br
        if not ok:
            if cls == 'normal':
                self.rej_in_range.append((args, kw, br, est))
            return br
        self.acc += 1
        with mp.workdps(50):
            e = float(abs((mpf(v) - R) / R))
        self.err[cls].append(e)
        rr = e / est if est > 0 else (0.0 if e == 0 else math.inf)
        self.ratio.append(rr)
        if e > est:
            self.above.append((args, kw, br, e / EPS, est / EPS))
        if self.worst is None or e > self.worst[0]:
            self.worst = (e, args, kw, br)
        return br

    def summary(self):
        def pct(v, p):
            if not v: return None
            v = sorted(v); return v[min(len(v) - 1, int(p * (len(v) - 1) + 0.5))]
        out = {'suite': self.name, 'inputs': self.N, 'accepted': self.acc, 'exceptions': len(self.exc),
               'errors_above_estimate': len(self.above), 'max_err_over_est': max(self.ratio) if self.ratio else None,
               'false_overflow': len(self.false_of), 'false_underflow': len(self.false_uf),
               'rejected_normal_in_range': len(self.rej_in_range), 'range_uncertain': len(self.uncertain),
               'unreliable_reference': self.unreliable, 'branches': self.branches, 'time_s': round(time.time() - self.t0, 1)}
        for cls in ('normal', 'subnormal'):
            v = self.err[cls]
            out[cls] = {'accepted': len(v), 'max_eps': max(v) / EPS if v else None,
                        'median_eps': statistics.median(v) / EPS if v else None, 'p95_eps': pct(v, 0.95) / EPS if v else None}
        out['worst'] = None if self.worst is None else {'err_eps': self.worst[0] / EPS, 'args': self.worst[1], 'kw': self.worst[2], 'branch': self.worst[3]}
        out['examples'] = {'above': self.above[:5], 'false_overflow': self.false_of[:5], 'false_underflow': self.false_uf[:5],
                           'rejected_in_range': self.rejected_examples(), 'range_uncertain': self.uncertain[:5], 'exceptions': self.exc[:5]}
        out.update(self.extra)
        return out

    def rejected_examples(self):
        return [(a, k, b, e) for a, k, b, e in self.rej_in_range[:5]]


def lu(rng, lo, hi):
    return 10**rng.uniform(lo, hi)


# ---------------------------------------------------------------- suites
def suite_m_sweep():
    """m in {1,2,4,8,16,100,1000,2000,20000,100000}; n in four bands; seed 101."""
    st = Stats('m_sweep'); rng = random.Random(101)
    for m in [1, 2, 4, 8, 16, 100, 1000, 2000, 20000, 100000]:
        cnt = 120 if m <= 100 else 60
        for i in range(cnt):
            u = rng.random()
            if u < 0.3: n = rng.uniform(-(m + 1), 0) * 0.999
            elif u < 0.7: n = rng.uniform(-3, 12)
            elif u < 0.85: n = rng.uniform(0, min(m, 1000))
            else: n = float(rng.randint(-min(m, 50), 50))
            if n <= -(m + 1): n = -m - 0.5
            a = lu(rng, -2, 2); b = lu(rng, -2, 2); r = lu(rng, -3, 4); x = r * b / a
            st.add((x, a, b, n, m))
    return st


def suite_n_zero_b_zero_x_zero():
    """n = 0 (I = x^{m+1}/(m+1)), b = 0 (monomial), x = 0; seed 102."""
    st = Stats('n0_b0_x0'); rng = random.Random(102)
    for i in range(400):
        m = rng.choice([1, 2, 3, 4, 8, 16, 100, 1000]); a = lu(rng, -3, 3); b = lu(rng, -3, 3); x = lu(rng, -3, 3)
        st.add((x, a, b, 0.0, m))
    for i in range(400):
        m = rng.choice([1, 2, 3, 4, 8, 16, 100]); n = rng.uniform(-(m + 1), 20) * 0.999
        st.add((lu(rng, -5, 5), lu(rng, -5, 5), 0.0, n, m))
    for i in range(50):
        m = rng.choice([1, 2, 4]); st.add((0.0, lu(rng, -3, 3), lu(rng, -3, 3) * rng.choice([0, 1]), rng.uniform(-m, 5), m))
    return st


def suite_log_adjacent():
    """Exponents at and next to the logarithmic cases n = -k (k = 1..m+1):
    exactly -k, -k +/- j ulp (j = 1..3), -k +/- 2^-e (e = 10, 20, 30, 40, 48, 52); seed 103."""
    st = Stats('log_adjacent'); rng = random.Random(103)
    exact_p = 0; tot_p = 0
    for m in [1, 2, 3, 4, 16]:
        for k in range(1, m + 2):
            ns = [float(-k)]
            v = float(-k)
            up = dn = v
            for j in range(3):
                up = math.nextafter(up, math.inf); dn = math.nextafter(dn, -math.inf); ns += [up, dn]
            for e in (10, 20, 30, 40, 48, 52):
                ns += [-k + 2.0**-e, -k - 2.0**-e]
            for n in ns:
                if n <= -(m + 1) - 1 + 1e-300 and False: pass
                if n <= -(m + 2): continue
                # exactness of p_j = n + j + 1 next to the logarithmic case (Sterbenz)
                pj = n + k
                tot_p += 1; exact_p += (mpf(pj) == mpf(n) + k)
                for r in (1e-3, 0.3, 1.0, 5.0, 1e3):
                    b = lu(rng, -1, 1); a = lu(rng, -1, 1); x = r * b / a
                    st.add((x, a, b, n, m))
    st.extra['p_j_exact_next_to_log_cases'] = f'{exact_p}/{tot_p}'
    return st


def _solve_x(target_ln, a, b, n, m):
    """x with ln I(x) ~ target_ln (bisection on ln x in mpmath, using the reference)."""
    from refs_lib import R_beta
    lo, hi = -700.0, 700.0
    with mp.workdps(40):
        for _ in range(80):
            mid = (lo + hi) / 2
            x = math.exp(mid)
            if not math.isfinite(x) or x == 0: return None
            v = R_beta(x, a, b, n, m, 30)
            if v <= 0: lo = mid; continue
            if mp.log(v) < target_ln: lo = mid
            else: hi = mid
    return math.exp((lo + hi) / 2)


def suite_range_limits():
    """Results next to: largest finite number, smallest normal, smallest subnormal,
    rounding-to-zero threshold 2^-1075; b = 0 and b > 0; seed 104."""
    st = Stats('range_limits'); rng = random.Random(104)
    LN2 = math.log(2.0)
    targets = {'max': 1024 * LN2, 'min_normal': -1022 * LN2, 'min_subnormal': -1074 * LN2, 'zero_threshold': -1075 * LN2}
    for name, T in targets.items():
        for i in range(30):
            m = rng.choice([1, 2, 3, 4]); n = rng.choice([0.0, 0.5, -0.5, 1.0, 3.7, -1.0 if m > 1 else 2.0])
            b = rng.choice([0.0, 1.0, lu(rng, -2, 2)]); a = lu(rng, -2, 2)
            x0 = _solve_x(T, a, b, n, m)
            if x0 is None: continue
            for d in (-4, -2, -1, 0, 1, 2, 4):
                x = x0
                step = math.nextafter if d >= 0 else math.nextafter
                for _ in range(abs(d) * 3):
                    x = math.nextafter(x, math.inf if d > 0 else 0.0)
                st.add((x, a, b, n, m))
            for f in (0.9, 0.99, 1.01, 1.1, 2.0, 0.5):
                st.add((x0 * f, a, b, n, m))
    # subnormal and tiny a (b = 0) exactly as in the reported counterexample
    for k in range(1, 200):
        a = k * 5e-324
        st.add((1.0, a, 0.0, 1.0, 1)); st.add((1.0, a, 0.0, 0.5, 2))
    return st


def suite_scales():
    """Extreme scales: a, b, x from 1e-300 to 1e300 with a x / b in [1e-6, 1e6]; seed 105."""
    st = Stats('extreme_scales'); rng = random.Random(105)
    for i in range(1500):
        m = rng.choice([1, 2, 3, 4, 16]); n = rng.choice([rng.uniform(-(m + 1), 12) * 0.999, rng.uniform(-3, 3)])
        a = lu(rng, -300, 300); b = lu(rng, -300, 300); r = lu(rng, -6, 6); x = r * b / a
        if not (0 < x < math.inf): continue
        st.add((x, a, b, n, m))
    return st


def suite_transitions():
    """Dense scans of r across the closed/series switching point (kappa = kappa_max),
    m in {1,2,4,8,9,16}; and m = M_SWITCH, M_SWITCH+1 across the series/series2 order; seed 106."""
    st = Stats('branch_transitions'); rng = random.Random(106)
    for m in [1, 2, 4, 8, 9, 16]:
        for n in (-0.9, 0.5, 3.0, -1.0 if m > 1 else -0.5, 40.0):
            # switching point estimate r* = 2[(m+1)/8]^{1/m}; scan r in [r*/4, 4 r*]
            rs = 2 * ((m + 1) / 8.0)**(1.0 / m)
            for i in range(41):
                r = rs * 4**((i - 20) / 20)
                b = lu(rng, -1, 1); a = 3.0; x = r * b / a
                st.add((x, a, b, n, m))
    return st


def suite_kappa_max():
    """kappa_max in {2,4,8,16,32,64}: m = 1, exponents 1/2, -9/10, -0.999, -1, -3/2, -1.99,
    (a,b) in {(3,1),(7,5)}, a x/b in [1e-6,1e6], 361 points (as E4(c))."""
    res = {}
    for km in (2.0, 4.0, 8.0, 16.0, 32.0, 64.0):
        st = Stats(f'kappa_max={km:g}'); terms = 0; worst_per_n = {}
        for (a, b) in ((3.0, 1.0), (7.0, 5.0)):
            for n in (0.5, -0.9, -0.999, -1.0, -1.5, -1.99):
                for i in range(361):
                    r = 10**(-6 + 12 * i / 360); x = r * b / a
                    st.add((x, a, b, n, 1), {'kappa_max': km})
        res[km] = st
    return res


def suite_cap():
    """Iteration cap K in {50, 100, 500, 2000, 10000}: inputs where the series needs many terms
    (large n, r near the switching point, m up to 4); seed 107."""
    res = {}
    rng = random.Random(107)
    inputs = []
    for i in range(300):
        m = rng.choice([1, 2, 3, 4]); n = rng.choice([rng.uniform(-(m + 1), 12) * 0.999, lu(rng, 1, 3.5)])
        r = lu(rng, -2, 1.5); b = lu(rng, -1, 1); a = lu(rng, -1, 1); x = r * b / a
        inputs.append((x, a, b, n, m))
    refs = [reference(*z) for z in inputs]
    for K in (50, 100, 500, 2000, 10000):
        st = Stats(f'cap={K}')
        for z, R in zip(inputs, refs):
            st.add(z, {'cap': K}, ref=R)
        res[K] = st
    return res


SUITES = {'m_sweep': suite_m_sweep, 'n0_b0_x0': suite_n_zero_b_zero_x_zero, 'log_adjacent': suite_log_adjacent,
          'range_limits': suite_range_limits, 'extreme_scales': suite_scales, 'transitions': suite_transitions,
          'kappa_max': suite_kappa_max, 'cap': suite_cap}

if __name__ == '__main__':
    out = sys.argv[2]
    names = sys.argv[3:] or list(SUITES)
    allres = []
    for nm in names:
        r = SUITES[nm]()
        sts = list(r.values()) if isinstance(r, dict) else [r]
        for st in sts:
            sm = st.summary(); allres.append(sm)
            print(json.dumps({k: sm[k] for k in sm if k not in ('examples',)}, default=str), flush=True)
    with open(out + '.json', 'w') as f:
        json.dump(allres, f, indent=1, default=str)
