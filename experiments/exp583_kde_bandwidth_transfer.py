#!/usr/bin/env python3
"""exp583: transfer motif I (flat optimum asymmetry) to KDE bandwidth.

Motif I in exp565 (evolution strategy) and exp575 (secretary): narrowing
the optimum parameter to half hurts more than widening it to double.
For kernel density estimation MISE ~ A/(n h) + B h^4 (bias exponent
p=4 in f_p(x) = (p/x + x^p)/(p+1)), so the asymmetry should REVERSE:
doubling h should hurt about twice as much as halving it.
Alternative mechanism: histogram, MISE ~ A/(n w) + B w^2 (p=2), weaker
reversal. Robustness: bimodal Gaussian mixture. Exact MISE closed forms
for Gaussian mixtures + paired Monte Carlo ISE on a grid (FFT).
"""
import math
import statistics

import numpy as np

STD = [(1.0, 0.0, 1.0)]
BIMODAL = [(0.5, -1.5, 0.5), (0.5, 1.5, 0.5)]


def phi(s, x):
    return math.exp(-x * x / (2 * s * s)) / (s * math.sqrt(2 * math.pi))


def mise_kde(h, n, comps=STD):
    int_f2 = sum(wi * wj * phi(math.sqrt(si**2 + sj**2), mi - mj)
                 for wi, mi, si in comps for wj, mj, sj in comps)
    e_pair = sum(wi * wj * phi(math.sqrt(si**2 + sj**2 + 2 * h * h), mi - mj)
                 for wi, mi, si in comps for wj, mj, sj in comps)
    e_cross = sum(wi * wj * phi(math.sqrt(si**2 + sj**2 + h * h), mi - mj)
                  for wi, mi, si in comps for wj, mj, sj in comps)
    e_fhat2 = (1.0 / n) / (2 * math.sqrt(math.pi) * h) + (1 - 1.0 / n) * e_pair
    return e_fhat2 - 2 * e_cross + int_f2


def mise_hist(w, n, origin=0.0):
    """Exact histogram MISE for N(0,1), bins [origin+kw, origin+(k+1)w)."""
    sump2 = 0.0
    k0 = math.floor((-10 - origin) / w)
    k1 = math.ceil((10 - origin) / w)
    for k in range(k0, k1):
        a, b = origin + k * w, origin + (k + 1) * w
        p = 0.5 * (math.erf(b / math.sqrt(2)) - math.erf(a / math.sqrt(2)))
        sump2 += p * p
    return (1 - sump2) / (n * w) - sump2 / w + 1 / (2 * math.sqrt(math.pi))


def golden_min(f, lo=0.01, hi=3.0):
    for _ in range(200):
        m1 = lo + (hi - lo) * 0.3819660112501051
        m2 = lo + (hi - lo) * 0.6180339887498949
        if f(m1) < f(m2):
            hi = m2
        else:
            lo = m1
    h = (lo + hi) / 2
    return h, f(h)


def mc_ise(n=2000, reps=500, seed=583):
    """Paired ISE at h*/2, h*, 2h* via binned FFT convolution."""
    h_star, _ = golden_min(lambda h: mise_kde(h, n))
    dx, lo, hi = 0.01, -8.0, 8.0
    grid = np.arange(lo, hi + dx / 2, dx)
    f_true = np.exp(-grid**2 / 2) / math.sqrt(2 * math.pi)
    size = 4096
    kernels = {}
    for label, h in [("half", h_star / 2), ("star", h_star), ("double", 2 * h_star)]:
        t = (np.arange(size) - size // 2) * dx
        kern = np.exp(-t**2 / (2 * h * h)) / (h * math.sqrt(2 * math.pi))
        kernels[label] = np.fft.rfft(np.fft.ifftshift(kern))
    rng = np.random.default_rng(seed)
    out = {k: [] for k in kernels}
    for _ in range(reps):
        x = rng.standard_normal(n)
        counts, _ = np.histogram(x, bins=np.append(grid - dx / 2, hi + dx / 2))
        padded = np.zeros(size)
        padded[:len(counts)] = counts
        spec = np.fft.rfft(padded)
        for label in kernels:
            fhat = np.fft.irfft(spec * kernels[label], size)[:len(grid)] / n
            out[label].append(float(np.sum((fhat - f_true) ** 2) * dx))
    return h_star, out


def main():
    n = 2000
    h, m = golden_min(lambda h: mise_kde(h, n))
    half = mise_kde(h / 2, n) / m
    double = mise_kde(2 * h, n) / m
    print(f"KDE exact n={n} h*={h:.4f} MISE*={m:.6f}")
    print(f"  half_ratio={half:.4f} double_ratio={double:.4f} "
          f"double/half={double/half:.4f} penalty_ratio={(double-1)/(half-1):.4f}")
    print(f"  AMISE p=4: half=1.6125 double=3.6000 double/half=2.2326")
    w, mw = golden_min(lambda w: mise_hist(w, n), 0.02, 3.0)
    wh, wd = mise_hist(w / 2, n) / mw, mise_hist(2 * w, n) / mw
    print(f"HIST exact n={n} w*={w:.4f} MISE*={mw:.6f} half={wh:.4f} "
          f"double={wd:.4f} double/half={wd/wh:.4f} (AMISE p=2: 1.4167/1.6667/1.1765)")
    for nn in (200, 20000):
        hh, _ = golden_min(lambda h: mise_kde(h, nn))
        print(f"  h*(n={nn})={hh:.4f}")
    h200, _ = golden_min(lambda h: mise_kde(h, 200))
    h20000, _ = golden_min(lambda h: mise_kde(h, 20000))
    print(f"  h* ratio 20000/200={h20000/h200:.4f} (n^-1/5={100**-0.2:.4f})")
    hb, mb = golden_min(lambda h: mise_kde(h, n, BIMODAL))
    bh = mise_kde(hb / 2, n, BIMODAL) / mb
    bd = mise_kde(2 * hb, n, BIMODAL) / mb
    print(f"BIMODAL exact n={n} h*={hb:.4f} MISE*={mb:.6f} half={bh:.4f} "
          f"double={bd:.4f} double/half={bd/bh:.4f}")
    h_star, ise = mc_ise()
    print(f"MC paired reps={len(ise['star'])} n={n} h*={h_star:.4f}")
    for label in ("half", "star", "double"):
        v = ise[label]
        mean, med = statistics.mean(v), statistics.median(v)
        se = statistics.stdev(v) / math.sqrt(len(v))
        print(f"  {label}: mean_ISE={mean:.6f} (SE {se:.6f}) median={med:.6f} "
              f"mean/median={mean/med:.4f} ratio_of_means={mean/statistics.mean(ise['star']):.4f}")


if __name__ == "__main__":
    main()
