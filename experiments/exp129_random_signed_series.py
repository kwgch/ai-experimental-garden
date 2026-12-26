#!/usr/bin/env python3
"""Exp129: distribution of S_alpha = sum_n eps_n n^-alpha, eps Rademacher.

Theory: var = zeta(2a), excess kurtosis = -2 zeta(4a)/zeta(2a)^2.
a=1: var=pi^2/6, excess=-0.8 exactly.  a=2: excess=-12/7 and
median|S|=1 exactly (first term +-1, remainder bounded by
sum_{n>=2} n^-2 = 0.645 < 2 and symmetric, so P(|S|<1)=1/2).
Gaussian alternative: excess 0, median|S|=0.6745 sd, P(|S|>2sd)=0.0455.
MC: K=2000 explicit terms + Gaussian tail with the exact tail variance
(tail 4th cumulant is negligible).  Independent check: Gil-Pelaez
inversion of the characteristic function prod cos(t n^-a) * tail factor.
Summaries use median|S| and tail probabilities, not only mean/sd, because
the mass moves to shoulders near +-1 rather than the centre.
"""
import math
import sys

import numpy as np

K = 2000


def zeta_tail(s, k=K):
    """sum_{n>k} n^-s by Euler-Maclaurin (s>1)."""
    return (k ** (1 - s) / (s - 1) - 0.5 * k ** (-s)
            + s / 12 * k ** (-s - 1))


def zeta_approx(s, k=200000):
    n = np.arange(1, k + 1, dtype=np.float64)
    return float(np.sum(n ** (-s)) + zeta_tail(s, k))


def theory(alpha):
    var = zeta_approx(2 * alpha)
    excess = -2 * zeta_approx(4 * alpha) / var ** 2
    return var, math.sqrt(var), excess


def sample(alpha, trials, seed):
    rng = np.random.default_rng(seed)
    w = np.arange(1, K + 1, dtype=np.float64) ** (-alpha)
    tail_sd = math.sqrt(zeta_tail(2 * alpha))
    out = np.empty(trials)
    chunk = 10000
    for i in range(0, trials, chunk):
        m = min(chunk, trials - i)
        bits = np.unpackbits(
            rng.integers(0, 256, size=(m, K // 8), dtype=np.uint8), axis=1)
        signs = 2.0 * bits - 1.0
        out[i:i + m] = signs @ w + rng.normal(0.0, tail_sd, size=m)
    return out


def cf_cdf(alpha, x, t_max=40.0, dt=0.01):
    """P(S<=x) by Gil-Pelaez: 1/2 - (1/pi) int Im(e^{-itx} phi(t))/t dt."""
    w = np.arange(1, K + 1, dtype=np.float64) ** (-alpha)
    tail_var = zeta_tail(2 * alpha)
    ts = np.arange(0.0, t_max + dt, dt)
    phi = np.empty_like(ts)
    for i in range(0, len(ts), 500):
        tt = ts[i:i + 500]
        phi[i:i + 500] = (np.prod(np.cos(np.outer(tt, w)), axis=1)
                          * np.exp(-0.5 * tail_var * tt ** 2))
    integrand = np.sin(-ts * x) * phi / np.where(ts == 0, 1.0, ts)
    integrand[0] = -x  # limit t->0
    # Simpson (len(ts) is odd for t_max/dt even)
    h = dt
    total = (integrand[0] + integrand[-1]
             + 4 * integrand[1:-1:2].sum() + 2 * integrand[2:-1:2].sum())
    return 0.5 - total * h / 3 / math.pi


def report(alpha, trials, seed, label):
    var, sd_th, excess_th = theory(alpha)
    s = sample(alpha, trials, seed)
    sd = float(s.std())
    excess = float(np.mean(s ** 4) / sd ** 4 - 3)
    med_abs = float(np.median(np.abs(s)))
    p_tail2 = float(np.mean(np.abs(s) > 2 * sd_th))
    p_centre = float(np.mean(np.abs(s) < 0.5))
    q90_abs = float(np.quantile(np.abs(s), 0.9))
    print(f"[{label}] alpha={alpha} trials={trials} sd={sd:.4f} "
          f"(theory {sd_th:.4f}) excess_kurt={excess:.4f} "
          f"(theory {excess_th:.4f}) median|S|={med_abs:.4f} "
          f"med/sd={med_abs/sd_th:.4f} P(|S|>2sd_th)={p_tail2:.4f} "
          f"P(|S|<0.5)={p_centre:.4f} q90|S|={q90_abs:.4f}", flush=True)
    # shoulder check: density in bins of width 0.5
    bins = [float(np.mean((np.abs(s) >= a) & (np.abs(s) < a + 0.5)))
            for a in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5)]
    print("  P(|S| in [a,a+0.5)) a=0,0.5,...: "
          + " ".join(f"{b:.4f}" for b in bins), flush=True)
    return s


def main():
    smoke = "--smoke" in sys.argv
    trials = 20000 if smoke else 400000
    report(1.0, trials, 129000, "main")
    report(1.0, trials // 2, 929000, "altseed")
    report(0.75, trials, 129750, "robustness a=0.75")
    report(2.0, trials, 129200, "robustness a=2")
    for x in (0.5, 1.0, 2.5651):
        f = cf_cdf(1.0, x)
        print(f"[cf-check] alpha=1 F({x})={f:.5f} "
              f"P(|S|<{x})={2*f-1:.5f} P(|S|>{x})={2*(1-f):.5f}",
              flush=True)
    f = cf_cdf(2.0, 0.5)
    print(f"[cf-check] alpha=2 P(|S|<0.5)={2*f-1:.5f}", flush=True)


if __name__ == "__main__":
    main()
