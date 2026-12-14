"""make_figures.py -- regenerates the manuscript figures with the binary-exponent reference."""
import math, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpmath import mp, mpf
from stable_eval import *
plt.rcParams.update({"font.size": 10, "font.family": "serif", "mathtext.fontset": "cm"})
a, b, n = 3.0, 1.0, -0.9
xstar = b / (a * (n + 1))

# ---- Figure 1: error landscape
xs = np.logspace(-2, 6, 400)
e1 = [max(relerr(I_F1_naive(x, a, b, n, 1), ref_I(x, a, b, n, 1)), 1e-18) for x in xs]
e2 = [max(relerr(I_F2_naive(x, a, b, n, 1), ref_I(x, a, b, n, 1)), 1e-18) for x in xs]
fig, ax = plt.subplots(figsize=(6.4, 3.6))
ax.loglog(xs, e2, ".", ms=3, color="C3", label=r"$F_2$ (parts form)")
ax.loglog(xs, e1, ".", ms=3, color="C0", label=r"$F_1$ (substitution form)")
ax.axhline(EPS64, ls=":", color="gray", lw=0.8); ax.text(1.2e-2, EPS64 * 1.25, r"$\epsilon_{\rm mach}$", color="gray", fontsize=8)
ax.axvline(xstar, ls="-.", color="C2", lw=1); ax.text(xstar * 1.15, 3e-13, r"$x^\star=\frac{b}{a(n+1)}$", color="C2", fontsize=9)
ax.set_xlabel(r"$x$"); ax.set_ylabel(r"relative error of $F(x)-F(0)$"); ax.set_ylim(2e-17, 3e-12); ax.legend(loc="upper right", fontsize=8)
fig.tight_layout(); fig.savefig("fig_error_landscape.pdf"); plt.close(fig)

# ---- Figure 2: anatomy of the cancellation point
def Fv(x, form):
    u = a * x + b
    if form == 1: return u**(n + 2) / (a * a * (n + 2)) - b * u**(n + 1) / (a * a * (n + 1))
    return x * u**(n + 1) / (a * (n + 1)) - u**(n + 2) / (a * a * (n + 1) * (n + 2))
def Fref(x):
    with mp.workdps(80):
        x_, a_, b_, n_ = mpf(x), mpf(a), mpf(b), mpf(n)
        u = a_ * x_ + b_
        return u**(n_ + 2) / (a_**2 * (n_ + 2)) - b_ * u**(n_ + 1) / (a_**2 * (n_ + 1))
ds = np.logspace(-9, math.log10(0.4), 34)
v1, v2, i1, i2 = [], [], [], []
for d in ds:
    x = xstar * (1 + d); fr = Fref(x); r = ref_I(x, a, b, n, 1)
    v1.append(float(abs((mpf(Fv(x, 1)) - fr) / fr))); v2.append(float(abs((mpf(Fv(x, 2)) - fr) / fr)))
    i1.append(max(relerr(I_F1_naive(x, a, b, n, 1), r), 1e-18)); i2.append(max(relerr(I_F2_naive(x, a, b, n, 1), r), 1e-18))
fig, ax = plt.subplots(2, 1, figsize=(6.4, 5.6), gridspec_kw={"height_ratios": [1, 2]})
xx = np.linspace(0, 8, 300)
ax[0].plot(xx, np.abs((n + 1) * a * xx - b), color="k", lw=1); ax[0].axvline(xstar, ls="-.", color="C2", lw=1)
ax[0].text(xstar + 0.1, 1.0, r"$x^\star=b/[a(n+1)]$", color="C2", fontsize=9)
ax[0].set_xlabel(r"$x$"); ax[0].set_ylabel(r"$|(n+1)ax-b|$"); ax[0].set_xlim(0, 8)
ax[1].loglog(ds, v2, "-s", ms=3, color="C3", label=r"$F_2(x)$ (antiderivative value)")
ax[1].loglog(ds, v1, "-o", ms=3, color="C0", label=r"$F_1(x)$ (antiderivative value)")
ax[1].loglog(ds, i2, "--s", ms=3, mfc="none", color="C3", label=r"$F_2(x)-F_2(0)$ (definite integral)")
ax[1].loglog(ds, i1, "--o", ms=3, mfc="none", color="C0", label=r"$F_1(x)-F_1(0)$ (definite integral)")
ax[1].loglog(ds, EPS64 / ds, ":", color="gray", lw=0.9); ax[1].text(3e-8, 2.2e-8, r"$\epsilon_{\rm mach}/|\delta|$", color="gray", fontsize=8, rotation=-22)
ax[1].set_xlabel(r"$|\delta|$, where $x=x^\star(1+\delta)$"); ax[1].set_ylabel("relative error"); ax[1].legend(fontsize=7.5, loc="upper right")
fig.tight_layout(); fig.savefig("fig_anatomy_xstar.pdf"); plt.close(fig)

# ---- Figure 3: evaluation schemes
xs = np.logspace(-6, 6, 500)
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.6), sharey=True)
for k, (nn, lab) in enumerate([(-0.9, r"$n=-9/10$"), (-1 + 2.0**-20, r"$n=-1+2^{-20}$")]):
    ef, eo, ev = [], [], []
    for x in xs:
        r = ref_I(x, a, b, nn, 1)
        ef.append(max(relerr(I_F2_naive(x, a, b, nn, 1), r), 1e-18))
        eo.append(max(relerr(alg1_original(x, a, b, nn), r), 1e-18))
        ev.append(max(relerr(stable_I(x, a, b, nn, 1)[0], r), 1e-18))
    ax[k].loglog(xs, np.minimum(ef, 1e3), ".", ms=2.5, color="C3", label=r"$F_2(x)-F_2(0)$, direct")
    ax[k].loglog(xs, eo, ".", ms=2.5, color="C1", label="threshold hybrid (Section 5.1)")
    ax[k].loglog(xs, ev, ".", ms=2.5, color="C0", label="revised scheme (Algorithm 1)")
    ax[k].axhline(EPS64, ls=":", color="gray", lw=0.8)
    ax[k].set_title(lab, fontsize=10); ax[k].set_xlabel(r"$x$")
ax[0].set_ylabel(r"relative error of $I_1(x)$"); ax[0].set_ylim(2e-18, 1e4); ax[1].legend(fontsize=7.5, loc="upper right")
fig.tight_layout(); fig.savefig("fig_algorithm.pdf"); plt.close(fig)

# ---- Figure 4: error distributions
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.6))
xs = np.logspace(2, 5, 1500)
for m, ls in [(1, "-"), (2, "--"), (4, ":")]:
    e1, e2 = [], []
    for x in xs:
        r = ref_I(x, a, b, -0.875, m, dps=60)
        e1.append(relerr(I_F1_naive(x, a, b, -0.875, m), r) / EPS64)
        e2.append(relerr(I_F2_naive(x, a, b, -0.875, m), r) / EPS64)
    for e, c, lab in [(e1, "C0", rf"$F_1$, $m={m}$"), (e2, "C3", rf"$F_2$, $m={m}$")]:
        e = np.sort(np.maximum(e, 1e-2))
        ax[0].plot(e, np.arange(1, len(e) + 1) / len(e), ls, color=c, label=lab)
ax[0].set_xscale("log"); ax[0].set_xlabel(r"relative error / $\epsilon_{\rm mach}$"); ax[0].set_ylabel("empirical distribution function")
ax[0].set_title(r"$x\in[10^2,10^5]$, $n=-7/8$", fontsize=10); ax[0].legend(fontsize=7.5); ax[0].grid(alpha=.3)
xs = np.logspace(-6, 6, 2400)
for nn, c, lab in [(-0.9, "C0", r"$n=-9/10$"), (-0.99, "C1", r"$n=-99/100$"), (-1 + 2.0**-20, "C2", r"$n=-1+2^{-20}$"), (-1.9, "C4", r"$n=-19/10$")]:
    eo, ev = [], []
    for x in xs:
        r = ref_I(x, a, b, nn, 1)
        eo.append(relerr(alg1_original(x, a, b, nn), r) / EPS64); ev.append(relerr(stable_I(x, a, b, nn, 1)[0], r) / EPS64)
    ev = np.sort(np.maximum(ev, 1e-2)); eo = np.sort(np.maximum(eo, 1e-2))
    ax[1].plot(ev, np.arange(1, len(ev) + 1) / len(ev), "-", color=c, label=lab + ", Algorithm 1")
    ax[1].plot(eo, np.arange(1, len(eo) + 1) / len(eo), ":", color=c, label=lab + ", threshold hybrid")
ax[1].set_xscale("log"); ax[1].set_xlabel(r"relative error / $\epsilon_{\rm mach}$")
ax[1].set_title(r"$x\in[10^{-6},10^{6}]$, $m=1$", fontsize=10); ax[1].legend(fontsize=6.5); ax[1].grid(alpha=.3)
fig.tight_layout(); fig.savefig("fig_distribution.pdf"); plt.close(fig)
print("figures written")
