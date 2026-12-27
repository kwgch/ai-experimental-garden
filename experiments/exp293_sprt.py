#!/usr/bin/env python3
"""Experiment 293: SPRT (Wald sequential probability ratio test), exact lattice DP.

H0: p=0.5 vs H1: p=0.6, Bernoulli observations. LLR steps u=log(1.2) (success),
d=log(0.8) (failure). Stop when LLR >= a=log((1-beta)/alpha) (accept H1) or
LLR <= -b (accept H0). Exact stopping distribution by DP over (n, successes);
no Monte Carlo noise. Fixed-sample size by exact binomial tails.
Scale via env EXP293_SCALE (caps DP horizon for smoke runs).
"""
import math
import os

import numpy as np

P0, P1 = 0.5, 0.6
U = math.log(P1 / P0)
D = math.log((1 - P1) / (1 - P0))


def sprt_exact(p_true, alpha, beta=None, horizon=20000, truncate=None):
    """Exact SPRT stats under true p. Returns dict.

    DP state: prob[s] = P(s successes in n trials, not yet stopped).
    With truncate=N, at n=N decide by sign of LLR (forced decision).
    """
    if beta is None:
        beta = alpha
    a = math.log((1 - beta) / alpha)
    b = math.log((1 - alpha) / beta)
    prob = np.array([1.0])  # n=0, s=0
    stop_pmf = {}  # n -> prob stopping at n
    p_accept1 = 0.0
    p_accept0 = 0.0
    p_truncated = 0.0
    n = 0
    while n < horizon:
        n += 1
        new = np.zeros(n + 1)
        new[1:] += prob * p_true
        new[:-1] += prob * (1 - p_true)
        s = np.arange(n + 1)
        llr = s * U + (n - s) * D
        hi = llr >= a
        lo = llr <= -b
        if truncate is not None and n >= truncate:
            rest = ~(hi | lo)
            p_truncated = float(new[rest].sum())
            hi = hi | (rest & (llr >= 0))
            lo = lo | (rest & (llr < 0))
        p1 = float(new[hi].sum())
        p0 = float(new[lo].sum())
        if p1 + p0 > 0:
            stop_pmf[n] = p1 + p0
            p_accept1 += p1
            p_accept0 += p0
        prob = np.where(hi | lo, 0.0, new)
        if prob.sum() < 1e-14:
            break
    residual = float(prob.sum())
    ns = np.array(sorted(stop_pmf), dtype=float)
    ws = np.array([stop_pmf[int(x)] for x in ns])
    total = ws.sum()
    mean = float((ns * ws).sum() / total)
    cdf = np.cumsum(ws) / total

    def quantile(q):
        return float(ns[np.searchsorted(cdf, q)])

    return {
        "mean": mean, "median": quantile(0.5), "q90": quantile(0.9),
        "q99": quantile(0.99), "p_accept1": p_accept1,
        "p_accept0": p_accept0, "p_truncated": p_truncated,
        "residual": residual, "max_n": int(ns[-1]) if len(ns) else 0,
    }


def binom_sf(k, n, p):
    """P(X >= k) for X~Bin(n,p), via recurrence from mode-free direct sum in log space."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    # log-space sum (recurrence from i=0 underflows for large n, p=0.6)
    log_terms = [
        math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
        + i * math.log(p) + (n - i) * math.log(1 - p)
        for i in range(k, n + 1)
    ]
    m = max(log_terms)
    return math.exp(m) * sum(math.exp(x - m) for x in log_terms)


def fixed_sample_n(alpha):
    """Smallest n with a threshold c s.t. P0(X>=c)<=alpha and P1(X<c)<=alpha."""
    n = 10
    while n < 100000:
        # c must satisfy both; scan c near midpoint
        lo_c, hi_c = int(0.5 * n), int(0.65 * n) + 2
        for c in range(lo_c, hi_c + 1):
            if binom_sf(c, n, P0) <= alpha and (1 - binom_sf(c, n, P1)) <= alpha:
                return n, c, binom_sf(c, n, P0), 1 - binom_sf(c, n, P1)
        n += 1
    raise RuntimeError("not found")


def wald_mean(p_true, alpha):
    a = math.log((1 - alpha) / alpha)
    drift = p_true * U + (1 - p_true) * D
    if abs(drift) < 1e-12:
        var = p_true * U * U + (1 - p_true) * D * D
        return a * a / var
    # approx P(accept1) from Wald: (1-exp(-theta b))/(exp(theta a)-exp(-theta b))... use nominal
    num = (1 - alpha) * a - alpha * a if drift > 0 else alpha * a - (1 - alpha) * a
    return num / drift


def main():
    scale = float(os.environ.get("EXP293_SCALE", "1"))
    horizon = int(20000 * scale) if scale < 1 else 20000
    print(f"scale={scale} U={U:.5f} D={D:.5f} p_star={-D/(U-D):.5f}")
    for alpha in (0.01, 0.0001):
        for p in (0.5, 0.6):
            r = sprt_exact(p, alpha, horizon=horizon)
            err = r["p_accept1"] if p == 0.5 else r["p_accept0"]
            print(f"alpha={alpha:g} p={p}: E[N]={r['mean']:.2f} median={r['median']:.0f} "
                  f"q90={r['q90']:.0f} q99={r['q99']:.0f} err={err:.6f} "
                  f"wald_E={wald_mean(p, alpha):.1f} residual={r['residual']:.2e}")
        if scale >= 1:
            n, c, e0, e1 = fixed_sample_n(alpha)
            r6 = sprt_exact(0.6, alpha, horizon=horizon)
            print(f"alpha={alpha:g} fixed: n={n} c={c} err0={e0:.6f} err1={e1:.6f} "
                  f"E[N]p.6/n={r6['mean']/n:.3f}")
    for p in (0.45, 0.55, -D / (U - D), 0.7):
        r = sprt_exact(p, 0.01, horizon=horizon)
        print(f"alpha=0.01 p={p:.4f}: E[N]={r['mean']:.2f} median={r['median']:.0f} "
              f"q99={r['q99']:.0f} P(accept1)={r['p_accept1']:.6f} P(accept0)={r['p_accept0']:.6f}")
    for p in (0.5, 0.6):
        r = sprt_exact(p, 0.01, horizon=horizon, truncate=530)
        err = r["p_accept1"] if p == 0.5 else r["p_accept0"]
        print(f"truncated530 p={p}: E[N]={r['mean']:.2f} err={err:.6f} "
              f"p_truncated={r['p_truncated']:.6f}")


if __name__ == "__main__":
    main()
