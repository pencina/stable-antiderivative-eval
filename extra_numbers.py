"""extra_numbers.py -- remaining numbers quoted in the revised manuscript."""
import math, numpy as np
from mpmath import mp, mpf
from stable_eval import *
a, b, n = 3.0, 1.0, -0.9
P = print
# --- case study medians
xs = np.logspace(2, 5, 600)
for nn, lab in [(-0.9, "n=-9/10"), (-0.875, "n=-7/8")]:
    e1 = np.array([relerr(I_F1_naive(x, a, b, nn, 1), ref_I(x, a, b, nn, 1)) for x in xs])
    e2 = np.array([relerr(I_F2_naive(x, a, b, nn, 1), ref_I(x, a, b, nn, 1)) for x in xs])
    P(f"[case] {lab}: F1 median {np.median(e1):.2e} ({np.median(e1)/EPS64:.2f} eps), F2 median {np.median(e2):.2e} "
      f"({np.median(e2)/EPS64:.1f} eps), median pointwise ratio {np.median(e2/e1):.2f}, ratio of medians {np.median(e2)/np.median(e1):.2f}")
# snippet point
x = 1e4
P(f"[snippet] x=1e4: F1 {relerr(I_F1_naive(x,a,b,n,1), ref_I(x,a,b,n,1)):.2e}, F2 {relerr(I_F2_naive(x,a,b,n,1), ref_I(x,a,b,n,1)):.2e}")
# --- cancellation point
xstar = b / (a * (n + 1))
def F1v(x):
    u = a * x + b
    return u**(n + 2) / (a * a * (n + 2)) - b * u**(n + 1) / (a * a * (n + 1))
def F2v(x):
    u = a * x + b
    return x * u**(n + 1) / (a * (n + 1)) - u**(n + 2) / (a * a * (n + 1) * (n + 2))
def Fref(x):
    with mp.workdps(80):
        x_, a_, b_, n_ = mpf(x), mpf(a), mpf(b), mpf(n)
        u = a_ * x_ + b_
        return u**(n_ + 2) / (a_**2 * (n_ + 2)) - b_ * u**(n_ + 1) / (a_**2 * (n_ + 1))
P(f"[xstar] fl(x*) = {xstar!r}")
d1, d2 = [], []
for d in np.concatenate([np.logspace(-8, math.log10(0.5), 60), -np.logspace(-8, math.log10(0.5), 60)]):
    x = xstar * (1 + d)
    r = ref_I(x, a, b, n, 1)
    d1.append(relerr(I_F1_naive(x, a, b, n, 1), r)); d2.append(relerr(I_F2_naive(x, a, b, n, 1), r))
P(f"[xstar] definite integral, |delta| in [1e-8,0.5], 120 points: F1 {min(d1):.1e}..{max(d1):.1e} (median {np.median(d1):.1e}); "
  f"F2 {min(d2):.1e}..{max(d2):.1e} (median {np.median(d2):.1e})")
for d in (1e-8, 1e-6, 1e-4):
    x = xstar * (1 + d)
    fr = Fref(x)
    P(f"[xstar] antiderivative value at delta={d:g}: F1 {float(abs((mpf(F1v(x))-fr)/fr)):.2e}, F2 {float(abs((mpf(F2v(x))-fr)/fr)):.2e}, eps/delta={EPS64/d:.1e}")
# --- small x
for x in (1e-2, 1e-4, 1e-6, 1e-8):
    r = ref_I(x, a, b, n, 1)
    P(f"[small x] x={x:g}: F1 {relerr(I_F1_naive(x,a,b,n,1), r):.2e}, F2 {relerr(I_F2_naive(x,a,b,n,1), r):.2e}, "
      f"divided differences {relerr(closed_dd(x,a,b,n,1)[0], r):.2e}, revised {relerr(stable_I(x,a,b,n,1)[0], r):.2e}")
# --- exp remark
aa, x = 3.0, 1e-8
with mp.workdps(60):
    ref = (mp.exp(mpf(aa)*mpf(x))*(mpf(aa)*mpf(x)-1)+1)/mpf(aa)**2
F = lambda z: math.exp(aa*z)*(aa*z-1)/aa**2
naive = F(x)-F(0.0); rew = (aa*x*math.exp(aa*x)-math.expm1(aa*x))/aa**2
P(f"[exp remark] naive {float(abs((mpf(naive)-ref)/ref)):.2e}, expm1 rewrite {float(abs((mpf(rew)-ref)/ref)):.2e}")
# --- submitted algorithm worst case, dense
for nn in (-0.9, -0.99):
    w = (0, 0)
    for x in np.linspace(0.25, 0.40, 4001):
        e = relerr(alg1_original(x, a, b, nn), ref_I(x, a, b, nn, 1)) / EPS64
        if e > w[0]: w = (e, x)
    F0 = abs(b**(nn+2)/(a*a*(nn+1)*(nn+2)))
    P(f"[alg1 submitted] n={nn}: worst {w[0]:.1f} eps at x={w[1]:.4f}; predicted |F1(0)|/I(0.3) = {F0/float(ref_I(0.3,a,b,nn,1)):.0f} eps")
# --- kappa of closed form at r=1 and terms needed
for m in (1, 2, 3, 4):
    P(f"[kappa] m={m}: kappa(r=1, n=-0.9) = {closed_dd(1.0,1.0,1.0,-0.9,m)[1]:.3g}; r where kappa=8: ", end="")
    lo, hi = 1e-3, 1e3
    for _ in range(60):
        mid = math.sqrt(lo*hi)
        if closed_dd(mid,1.0,1.0,-0.9,m)[1] > 8: lo = mid
        else: hi = mid
    w = hi/(1+hi)
    P(f"{hi:.3g}, w = {w:.3f}, series terms there = {series_pfaff(hi,1.0,1.0,-0.9,m)[1]}")
# --- revised scheme dense sweep, case study and others
for (m, nn, aa_, bb_) in [(1, -0.9, 3.0, 1.0), (1, -0.99, 3.0, 1.0), (2, -0.9, 3.0, 1.0), (4, -0.9, 3.0, 1.0)]:
    w = (0, 0, ''); 
    for x in np.logspace(-6, 6, 4801):
        v, br, est, ok = stable_I(x, aa_, bb_, nn, m)
        e = relerr(v, ref_I(x, aa_, bb_, nn, m)) / EPS64
        if e > w[0]: w = (e, x, br)
    P(f"[revised dense] m={m}, n={nn}: worst {w[0]:.1f} eps at x={w[1]:.3g} ({w[2]})")
