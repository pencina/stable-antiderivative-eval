"""
run_experiments.py -- experiments requested by the three reviewers.

    python3 run_experiments.py            # all experiments -> stdout (markdown)
    python3 run_experiments.py E1 E5      # selected ones

E1  predictor validation: m = 1..4, more exponents, float64 and float32,
    median / p95 / max statistics, zero-error accounting
E2  exponent near the poles n -> -1 and n -> -2
E3  series: stopping rule, iteration cap, Reviewer-1 counterexample, audit
E4  switching criterion: sensitivity and kappa(r) model
E5  accuracy and cost against alternative stable methods
E6  consistency of the high-precision reference (quadrature vs closed form)
E7  error-distribution figure (fig_error_distribution.pdf)
"""
import sys, math, time, random
import numpy as np
from mpmath import mp, mpf, quad
from stable_eval import *

random.seed(20261130)
P = lambda *a: print(*a, flush=True)


def stats(e):
    e = np.asarray(e, float)
    return np.median(e), np.percentile(e, 95), e.max()


# ------------------------------------------------------------------ E1
def E1():
    P("\n## E1. Predictor validation (x in [1e2,1e5], 600 log-spaced points, (a,b)=(3,1))\n")
    P("Errors in units of the working-precision eps. F2 for m >= 2 is T1 - T2 of eq. (4).\n"
      "- `ratio A`: median of pointwise RelErr(F2)/RelErr(F1), inner integral of T2 CORRECTLY ROUNDED "
      "(isolates the final subtraction, the model of Theorem 1).\n"
      "- `ratio B`: same, inner integral evaluated in working precision by the substitution form F1 "
      "(what a recursive implementation does). For m = 1 both are the antiderivative difference F2(x)-F2(0).\n"
      "- `F2max/kinf`: max F2 error (variant A) divided by kappa_expr,inf = (|n+m+1|+m)/|n+1|.\n"
      "- `zeros`: points (of 600) where RelErr(F1) = 0 exactly; these are excluded from the ratios.\n"
      "- exponents marked (d) are dyadic: n and every n+j+1 are exact in binary, so no exponent-rounding "
      "error enters the powers.\n")
    xs = np.logspace(2, 5, 600)
    a, b = 3.0, 1.0
    summary = []
    for T, eps, name in [(np.float64, EPS64, "float64"), (np.float32, EPS32, "float32")]:
        P(f"\n### {name}\n")
        P("| m | n | alpha | kappa_inf | ratio A | ratio B | F1 med | F1 p95 | F1 max | F2 med | F2 p95 | F2 max | F2max/kinf | zeros |")
        P("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for m in (1, 2, 3, 4):
            ns = [(0.5, 1), (-0.5, 1), (-0.875, 1), (-0.9375, 1), (-0.984375, 1), (-0.99609375, 1),
                  (-0.9, 0), (-0.95, 0), (-0.99, 0), (-1.5, 1), (-1.9, 0)]
            if m >= 2: ns.append((-2.5, 1))
            if m >= 3: ns.append((-3.5, 1))
            for n, dy in ns:
                nT = float(T(n))
                e1, e2, e2b = [], [], []
                for x in xs:
                    xT = float(T(x))
                    ref = ref_I(xT, a, b, nT, m, dps=60)
                    e1.append(relerr(I_F1_naive(xT, a, b, nT, m, T), ref) / eps)
                    e2.append(relerr(I_F2_naive(xT, a, b, nT, m, T), ref) / eps)
                    if m >= 2:
                        inner = I_F1_naive(xT, a, b, T(nT) + T(1), m - 1, T)
                        e2b.append(relerr(I_F2_naive(xT, a, b, nT, m, T, inner=inner), ref) / eps)
                e1, e2 = np.array(e1), np.array(e2)
                e2b = np.array(e2b) if m >= 2 else e2
                nz = e1 > 0
                alpha = abs(n + m + 1) / abs(n + 1)
                kinf = (abs(n + m + 1) + m) / abs(n + 1)
                s1, s2 = stats(e1), stats(e2)
                if dy and n > -1: summary.append((name, m, n, alpha, kinf, s2[0], s2[2]))
                P(f"| {m} | {n:g}{' (d)' if dy else ''} | {alpha:.2f} | {kinf:.2f} | {np.median(e2[nz]/e1[nz]):.2f} | "
                  f"{np.median(e2b[nz]/e1[nz]):.2f} | {s1[0]:.2f} | {s1[1]:.1f} | {s1[2]:.1f} | {s2[0]:.1f} | {s2[1]:.1f} | {s2[2]:.1f} | "
                  f"{s2[2]/kinf:.2f} | {int((~nz).sum())} |")
    for name in ("float64", "float32"):
        sm = [s for s in summary if s[0] == name]
        al = np.array([s[3] for s in sm]); ki = np.array([s[4] for s in sm])
        md = np.array([s[5] for s in sm]); mx = np.array([s[6] for s in sm])
        P(f"\nSummary over the {len(sm)} {name} configurations with dyadic n > -1 (alpha from {al.min():.3g} to {al.max():.4g}): "
          f"F2 median error / alpha in [{(md/al).min():.2f}, {(md/al).max():.2f}] eps; "
          f"F2 max error / kappa_inf in [{(mx/ki).min():.2f}, {(mx/ki).max():.2f}] eps; "
          f"log-log slope of F2 median error vs alpha = {np.polyfit(np.log(al), np.log(md), 1)[0]:.2f}.")


# ------------------------------------------------------------------ E2
def E2():
    P("\n## E2. Exponent near the poles (max relative error over x in [1e-6,1e6], 241 points, (a,b)=(3,1))\n")
    P("`Alg. 1 (submitted)` = series for ax <= 0.9b, else F1(x)-F1(0). `revised` = stable_I. "
      "Entries are relative errors (not eps units); n = pole + delta.\n")
    xs = np.logspace(-6, 6, 241)
    a, b = 3.0, 1.0
    P("| m | pole | delta | F1(x)-F1(0) | Alg. 1 (submitted) | revised | revised, eps units |")
    P("|---|---|---|---|---|---|---|")
    cases = [(1, -1.0), (1, -2.0), (2, -1.0), (2, -2.0), (2, -3.0)]
    for m, pole in cases:
        for d in [2.0**-10, 2.0**-20, 2.0**-30, 2.0**-40, 2.0**-48, 0.0, -2.0**-48, -2.0**-20]:
            n = pole + d
            if n <= -(m + 1) and d <= 0:  # outside the convergent-at-large-x theory but still a valid integral
                pass
            eF, eA, eR = 0.0, 0.0, 0.0
            for x in xs:
                ref = ref_I(x, a, b, n, m)
                if d != 0.0:
                    with np.errstate(all='ignore'):
                        eF = max(eF, relerr(I_F1_naive(x, a, b, n, m), ref))
                        if m == 1 and n > -2:
                            eA = max(eA, relerr(alg1_original(x, a, b, n), ref))
                eR = max(eR, relerr(stable_I(x, a, b, n, m)[0], ref))
            fF = f"{eF:.1e}" if d != 0.0 else "undefined (1/0)"
            fA = f"{eA:.1e}" if (d != 0.0 and m == 1 and n > -2) else ("undefined" if d == 0.0 else "n/a")
            ds = "0" if d == 0 else f"{'-' if d<0 else '+'}2^{int(math.log2(abs(d)))}"
            P(f"| {m} | {pole:g} | {ds} | {fF} | {fA} | {eR:.1e} | {eR/EPS64:.1f} |")


# ------------------------------------------------------------------ E3
def E3():
    P("\n## E3. Series termination and iteration limit\n")
    a, b, x, n = 1.0, 1.0, 0.9, 1000.0
    ref = ref_I(x, a, b, n, 1)
    s, k, ok = series_binomial(x, a, b, n, 1)
    v, br, est, okv = stable_I(x, a, b, n, 1)
    P(f"Reviewer-1 counterexample a=b=1, x=0.9, n=1000: submitted series stops at k={k}, converged={ok}, "
      f"relative error {relerr(s, ref):.6f}; Algorithm 1 (submitted) returns it silently. "
      f"Revised scheme: branch `{br}`, relative error {relerr(v, ref)/EPS64:.0f} eps "
      f"(a-priori estimate {est/EPS64:.0f} eps; the function's own condition number is n+m+1 = 1002).\n")

    P("### Terms used and accuracy, m = 1, (a,b) = (1,1)\n")
    P("| n | r = ax/b | submitted series: k | converged | rel. err (eps) | revised: branch | terms | rel. err (eps) | estimate (eps) |")
    P("|---|---|---|---|---|---|---|---|---|")
    for n in [-1.9, -1.5, -0.9, 0.5, 10.0, 100.0, 1000.0]:
        for r in [0.01, 0.1, 0.5, 0.9]:
            ref = ref_I(r, 1.0, 1.0, n, 1)
            s, k, ok = series_binomial(r, 1.0, 1.0, n, 1)
            v, br, est, _ = stable_I(r, 1.0, 1.0, n, 1)
            terms = series_pfaff(r, 1.0, 1.0, n, 1)[1] if br == 'series' else 0
            P(f"| {n:g} | {r:g} | {k} | {ok} | {relerr(s, ref)/EPS64:.3g} | {br} | {terms} | "
              f"{relerr(v, ref)/EPS64:.2f} | {est/EPS64:.0f} |")

    P("\n### Randomised audit of the revised scheme\n")
    for label, lo in [("domain of Theorem 1, n in (-(m+1), 12)", 1.0), ("outside it, n in (-(m+2), -(m+1))", 2.0)]:
        N = 6000
        worst = 0.0; worst_ratio = 0.0; fails = 0; nbr = {}; maxterms = 0; wcase = None; wflag = 0.0
        for _ in range(N):
            m = random.choice([1, 2, 3, 4])
            if lo == 1.0:
                n = random.uniform(-(m + 1.0), 12.0)
                if random.random() < 0.2:  # cluster near (and exactly on) the logarithmic cases
                    n = -random.choice(range(1, m + 1)) + random.choice([-1, 0, 1]) * 2.0**-random.randint(8, 50)
            else:
                n = random.uniform(-(m + 2.0), -(m + 1.0))
            a = 10**random.uniform(-2, 2); b = 10**random.uniform(-2, 2)
            x = b / a * 10**random.uniform(-8, 4)
            v, br, est, ok = stable_I(x, a, b, n, m)
            if br == 'overflow':
                continue
            e = relerr(v, ref_I(x, a, b, n, m))
            nbr[br] = nbr.get(br, 0) + 1
            fails += (not ok)
            if not ok: wflag = max(wflag, e)
            if br == 'series':
                maxterms = max(maxterms, series_pfaff(x, a, b, n, m)[1])
            if e > worst: worst, wcase = e, (m, round(n, 4), round(a * x / b, 4), br)
            worst_ratio = max(worst_ratio, e / est)
        P(f"**{label}** -- {N} random inputs, m in 1..4, a,b in [1e-2,1e2], ax/b in [1e-8,1e4]:")
        P(f"- branches: {nbr}; failure flags raised: {fails}" + (f" (worst actual error among flagged: {wflag/EPS64:.1f} eps)" if fails else ""))
        P(f"- worst relative error: {worst/EPS64:.1f} eps at (m, n, ax/b, branch) = {wcase}")
        P(f"- worst (actual error)/(a-priori estimate): {worst_ratio:.2f}")
        P(f"- largest number of series terms used: {maxterms}\n")


# ------------------------------------------------------------------ E4
def E4():
    P("\n## E4. Switching criterion\n")
    P("### (a) Algorithm 1 as submitted: worst relative error (eps) over ax/b in [1e-3, 30], 400 points, vs handoff r0\n")
    rs = np.logspace(-3, math.log10(30), 400)
    r0s = [0.3, 0.5, 0.7, 0.9, 0.95]
    P("| (a,b) | n | " + " | ".join(f"r0={r}" for r in r0s) + " |")
    P("|---|---|" + "---|" * len(r0s))
    for (a, b) in [(3.0, 1.0), (7.0, 5.0), (0.5, 2.0)]:
        for n in [0.5, -0.5, -0.9, -0.99, -0.999, -1.5, -1.9, -1.99]:
            row = []
            for r0 in r0s:
                w = 0.0
                for r in rs:
                    x = r * b / a
                    w = max(w, relerr(alg1_original(x, a, b, n, r0), ref_I(x, a, b, n, 1)))
                row.append(f"{w/EPS64:.0f}")
            P(f"| ({a:g},{b:g}) | {n:g} | " + " | ".join(row) + " |")

    P("\n### (b) Condition number kappa(r) of the divided-difference closed form vs the model (m+1) 2^m / r^m\n")
    P("| m | r | model | n=-1.9 | n=-1 | n=-0.9 | n=0.5 | n=5 |")
    P("|---|---|---|---|---|---|---|---|")
    for m in (1, 2, 3, 4):
        for r in [0.01, 0.1, 0.5, 1.0, 3.0, 10.0, 100.0]:
            ks = [closed_dd(r, 1.0, 1.0, n, m)[1] for n in (-1.9, -1.0, -0.9, 0.5, 5.0)]
            P(f"| {m} | {r:g} | {(m+1)*2**m/r**m:.3g} | " + " | ".join(f"{k:.3g}" for k in ks) + " |")

    P("\n### (c) Revised scheme: worst relative error (eps) / max series terms vs kappa_max, ax/b in [1e-6, 1e6], 361 points\n")
    rs = np.logspace(-6, 6, 361)
    kms = [2.0, 4.0, 8.0, 16.0, 32.0, 64.0]
    P("| m | (a,b) | n | " + " | ".join(f"kmax={k:g}" for k in kms) + " |")
    P("|---|---|---|" + "---|" * len(kms))
    for m in (1, 2, 4):
        for (a, b) in [(3.0, 1.0), (0.5, 2.0)]:
            for n in [0.5, -0.9, -0.999, -1.0, -1.5, -1.99]:
                row = []
                for km in kms:
                    w = 0.0; mt = 0
                    for r in rs:
                        x = r * b / a
                        v, br, est, ok = stable_I(x, a, b, n, m, kappa_max=km)
                        w = max(w, relerr(v, ref_I(x, a, b, n, m)))
                        if br == 'series':
                            mt = max(mt, series_pfaff(x, a, b, n, m)[1])
                        assert ok
                    row.append(f"{w/EPS64:.1f} / {mt}")
                P(f"| {m} | ({a:g},{b:g}) | {n:g} | " + " | ".join(row) + " |")


# ------------------------------------------------------------------ E5
def _pyF1(x, a, b, n, m):
    def F(z):
        u = a * z + b
        if m == 1:
            return u**(n + 2) / (a * a * (n + 2)) - b * u**(n + 1) / (a * a * (n + 1))
        s = 0.0
        for j in range(m, -1, -1):
            s += math.comb(m, j) * (-1)**(m - j) * b**(m - j) * u**(n + j + 1) / (n + j + 1)
        return s / a**(m + 1)
    return F(x) - F(0.0)

def _pyF2(x, a, b, n, m):
    F = lambda z: z * (a*z+b)**(n + 1) / (a * (n + 1)) - (a*z+b)**(n + 2) / (a * a * (n + 1) * (n + 2))
    return F(x) - F(0.0)

def _pyFact(x, a, b, n, m):
    c = a * a * (n + 1) * (n + 2)
    F = lambda z: (a * z + b)**(n + 1) * ((n + 1) * a * z - b) / c
    return F(x) - F(0.0)

_GLX, _GLW = np.polynomial.legendre.leggauss(20)
_GLX, _GLW = [float(v) for v in _GLX], [float(v) for v in _GLW]
def _gl20(x, a, b, n, m):
    h = 0.5 * x
    return h * sum(w * (h * (t + 1))**m * (a * h * (t + 1) + b)**n for t, w in zip(_GLX, _GLW))

def E5():
    from scipy.integrate import quad as squad
    P("\n## E5. Accuracy and cost against alternatives (x in [1e-6,1e6], 241 log-spaced points)\n")
    P("Pure-Python scalar implementations of every method (same interpreter overhead for all), "
      "time = mean per call over the grid, best of 5 repetitions. QUADPACK = scipy.integrate.quad "
      "(epsabs=0, epsrel=1e-13, limit=200). GL-20 = fixed 20-node Gauss-Legendre on [0,x].\n")
    xs = [float(v) for v in np.logspace(-6, 6, 241)]
    for (m, n, a, b) in [(1, -0.9, 3.0, 1.0), (1, -0.99, 3.0, 1.0), (2, -0.9, 3.0, 1.0), (3, -1.5, 7.0, 5.0)]:
        P(f"\n### m = {m}, n = {n}, (a,b) = ({a:g},{b:g})\n")
        refs = [ref_I(x, a, b, n, m) for x in xs]
        methods = [("F1(x)-F1(0), direct", lambda x: _pyF1(x, a, b, n, m))]
        if m == 1:
            methods += [("F2(x)-F2(0), direct", lambda x: _pyF2(x, a, b, n, m)),
                        ("factored product, direct", lambda x: _pyFact(x, a, b, n, m)),
                        ("Algorithm 1 (submitted)", lambda x: alg1_original(x, a, b, n))]
        methods += [("divided differences only (expm1/log1p)", lambda x: closed_dd(x, a, b, n, m)[0]),
                    ("positive-term series only (cap 2000)", lambda x: series_pfaff(x, a, b, n, m)[0]),
                    ("revised scheme (stable_I)", lambda x: stable_I(x, a, b, n, m)[0]),
                    ("GL-20 fixed quadrature", lambda x: _gl20(x, a, b, n, m)),
                    ("QUADPACK adaptive", lambda x: squad(lambda t: t**m * (a*t+b)**n, 0.0, x, epsabs=0, epsrel=1e-13, limit=200)[0])]
        P("| method | median err (eps) | p95 (eps) | max (eps) | time per call (us) |")
        P("|---|---|---|---|---|")
        for name, f in methods:
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                e = [relerr(f(x), r) / EPS64 for x, r in zip(xs, refs)]
                best = 1e9
                for _ in range(5):
                    t0 = time.perf_counter()
                    for x in xs: f(x)
                    best = min(best, (time.perf_counter() - t0) / len(xs))
            s = stats(e)
            P(f"| {name} | {s[0]:.3g} | {s[1]:.3g} | {s[2]:.3g} | {best*1e6:.2f} |")


# ------------------------------------------------------------------ E6
def E6():
    P("\n## E6. Reference consistency: 50-digit mpmath quadrature vs exact closed form (m=1, n=fl(-0.9), (a,b)=(3,1))\n")
    P("| x | rel. difference, quad on [0,x] | quad with breakpoints at decades |")
    P("|---|---|---|")
    n = -0.9
    worst = 0.0
    for x in [1e2, 3e2, 1e3, 3e3, 1e4, 3e4, 1e5]:
        ref = ref_I(x, 3.0, 1.0, n, 1)
        with mp.workdps(50):
            q1 = quad(lambda t: t * (3*t + 1)**mpf(n), [0, x])
            pts = [0] + [10.0**k for k in range(-2, 6) if 10.0**k < x] + [x]
            q2 = quad(lambda t: t * (3*t + 1)**mpf(n), pts)
            d1, d2 = float(abs((q1 - ref) / ref)), float(abs((q2 - ref) / ref))
        worst = max(worst, d1)
        P(f"| {x:g} | {d1:.1e} | {d2:.1e} |")
    P(f"\nmpmath {__import__('mpmath').__version__}; worst single-interval discrepancy {worst:.1e} "
      f"= {worst/EPS64:.2g} eps.")


# ------------------------------------------------------------------ E7
def E7():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    a, b, n = 3.0, 1.0, -0.875   # dyadic: no exponent-rounding error in the powers
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    xs = np.logspace(2, 5, 2000)
    for m, ls in [(1, "-"), (2, "--")]:
        e1, e2 = [], []
        for x in xs:
            ref = ref_I(x, a, b, n, m, dps=60)
            e1.append(relerr(I_F1_naive(x, a, b, n, m), ref) / EPS64)
            e2.append(relerr(I_F2_naive(x, a, b, n, m), ref) / EPS64)
        for e, c, lab in [(e1, "C0", f"$F_1$, m={m}"), (e2, "C3", f"$F_2$, m={m}")]:
            e = np.sort(np.maximum(e, 1e-2))
            ax[0].plot(e, np.arange(1, len(e) + 1) / len(e), ls, color=c, label=lab)
    ax[0].set_xscale("log"); ax[0].set_xlabel(r"relative error / $\epsilon_{\rm mach}$"); ax[0].set_ylabel("empirical CDF")
    ax[0].set_title(r"$x\in[10^2,10^5]$, $n=-7/8$"); ax[0].legend(); ax[0].grid(alpha=.3)
    xs = np.logspace(-6, 6, 2400)
    for nn, c in [(-0.9, "C0"), (-0.99, "C1"), (-1 + 2.0**-48, "C2"), (-1.9, "C4")]:
        eo, ev = [], []
        for x in xs:
            ref = ref_I(x, a, b, nn, 1)
            eo.append(relerr(alg1_original(x, a, b, nn), ref) / EPS64)
            ev.append(relerr(stable_I(x, a, b, nn, 1)[0], ref) / EPS64)
        lab = f"n={nn:g}" if nn != -1 + 2.0**-48 else r"$n=-1+2^{-48}$"
        ev = np.sort(np.maximum(ev, 1e-2)); eo = np.sort(np.maximum(eo, 1e-2))
        ax[1].plot(ev, np.arange(1, len(ev) + 1) / len(ev), "-", color=c, label=lab + " revised")
        ax[1].plot(eo, np.arange(1, len(eo) + 1) / len(eo), ":", color=c, label=lab + " Alg. 1 (submitted)")
    ax[1].set_xscale("log"); ax[1].set_xlabel(r"relative error / $\epsilon_{\rm mach}$")
    ax[1].set_title(r"$x\in[10^{-6},10^{6}]$, $m=1$"); ax[1].legend(fontsize=7); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig("fig_error_distribution.pdf"); fig.savefig("fig_error_distribution.png", dpi=130)
    P("\n## E7. Wrote fig_error_distribution.pdf / .png\n")


if __name__ == "__main__":
    todo = sys.argv[1:] or ["E1", "E2", "E3", "E4", "E5", "E6", "E7"]
    P("# Results of run_experiments.py")
    P(f"\nNumPy {np.__version__}, mpmath {__import__('mpmath').__version__}, Python {sys.version.split()[0]}; "
      f"reference: exact closed form evaluated with 60-160 significant digits on the binary inputs.")
    for name in todo:
        t0 = time.time()
        globals()[name]()
        P(f"\n_({name}: {time.time()-t0:.0f} s)_")
