#!/usr/bin/env python3
"""exp178: determinant offset vs excess kurtosis (Uncertainty177).

Predictions 1087-1092 recorded before running.
exp175 (n=32): Rademacher (excess kurtosis -2) offset +0.456,
Uniform (-1.2) +0.313 vs Gaussian (0): slope about -0.24 per unit.
Here: does Laplace (+3, variance 1) flip sign to about -0.72, and
does the offset stay constant in n (16/32/64) rather than vanish?
Centre check: n x n entries, n! permutation terms; mean/median/sd
of log|det| separated (heavy tail lives in |det|, not log|det|).
Alternative: offset is a finite-n effect decaying in n, or depends
on boundedness/discreteness rather than kurtosis (Laplace is
unbounded like Gaussian, so kurtosis and boundedness separate).
numpy slogdet for speed at n=64.
"""
import math, sys
import numpy as np

def gen(rng, n, kind, trials):
    if kind == "gauss":
        return rng.standard_normal((trials, n, n))
    if kind == "rademacher":
        return rng.choice([-1.0, 1.0], size=(trials, n, n))
    if kind == "uniform":
        return rng.uniform(-math.sqrt(3), math.sqrt(3), size=(trials, n, n))
    if kind == "laplace":  # variance 2b^2 = 1 -> b = 1/sqrt2, excess kurtosis +3
        return rng.laplace(0.0, 1 / math.sqrt(2), size=(trials, n, n))
    raise ValueError(kind)

def run(n, trials, seed):
    rng = np.random.default_rng(seed)
    stats = {}
    for kind in ["gauss", "rademacher", "uniform", "laplace"]:
        sign, logdet = np.linalg.slogdet(gen(rng, n, kind, trials))
        vals = logdet[sign != 0]
        stats[kind] = (float(vals.mean()), float(np.median(vals)),
                       float(vals.std()), len(vals))
    g = stats["gauss"]
    for kind, (mean, med, sd, cnt) in stats.items():
        se_diff = math.sqrt(sd**2 / cnt + g[2]**2 / g[3])
        print(f"n={n} {kind} trials={cnt} mean={mean:.4f} median={med:.4f} "
              f"sd={sd:.4f} offset_vs_gauss={mean-g[0]:+.4f} (SE {se_diff:.4f}) "
              f"sd_diff={sd-g[2]:+.4f}", flush=True)
    return stats

def main():
    if "--smoke" in sys.argv:
        run(16, 50, 1)
        return
    run(16, 600, 20261226)
    run(32, 500, 20261227)
    run(32, 300, 999)  # alt seed
    run(64, 250, 20261228)

if __name__ == "__main__":
    main()
