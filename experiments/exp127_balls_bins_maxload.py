#!/usr/bin/env python3
"""Exp127: balls into bins, maximum load.

m balls into n bins uniformly.  Position count = n bins; a given bin
count is Binomial(m, 1/n) ~ Poisson(m/n).  Expected number of bins
with load >= k is n * P(Poisson(lambda) >= k), whose factorial tail
puts the max where n*e^-lambda*lambda^k/k! ~ 1, i.e. k grows like
log n / log log n (about +1 per decade at these n), not like the
Gaussian-max sqrt(2 log n) and not saturating.
"""
import math
import sys

import numpy as np


def trial_stats(n, m, rng):
    counts = np.bincount(rng.integers(0, n, size=m), minlength=n)
    return counts.max(), (counts == 0).mean(), (counts == 1).mean()


def run(n, m, trials, seed):
    rng = np.random.default_rng(seed)
    mx, empty, single = [], [], []
    for _ in range(trials):
        a, b, c = trial_stats(n, m, rng)
        mx.append(a); empty.append(b); single.append(c)
    mx = np.array(mx, dtype=float)
    print(f"n={n} m={m} trials={trials} seed={seed} "
          f"max_mean={mx.mean():.4f} max_sd={mx.std(ddof=1):.4f} "
          f"max_se={mx.std(ddof=1)/math.sqrt(trials):.4f} "
          f"max_median={np.median(mx):.1f} "
          f"Pmax>=8={(mx>=8).mean():.3f} Pmax>=9={(mx>=9).mean():.3f} "
          f"empty={np.mean(empty):.5f} single={np.mean(single):.5f}",
          flush=True)
    return mx.mean()


def poisson_tail(lam, k):
    # P(Poisson(lam) >= k) by direct summation of the complement.
    term = math.exp(-lam)
    cdf = term
    for i in range(1, k):
        term *= lam / i
        cdf += term
    return 1.0 - cdf


def main():
    smoke = "--smoke" in sys.argv
    scale = 20 if smoke else 1
    means = {}
    for n, trials in [(2000, 2000), (20000, 600), (200000, 150)]:
        means[n] = run(n, n, max(trials // scale, 5), seed=127000 + n)
    run(200000, 200000, max(75 // scale, 5), seed=927000)
    run(20000, 40000, max(400 // scale, 5), seed=127200)
    print(f"increment_20k_to_200k={means[200000]-means[20000]:.4f}")
    print(f"increment_2k_to_20k={means[20000]-means[2000]:.4f}")
    for n in (2000, 20000, 200000):
        exp_bins = {k: n * poisson_tail(1.0, k) for k in range(5, 12)}
        print(f"theory n={n} expected bins>=k: " +
              " ".join(f"{k}:{v:.3f}" for k, v in exp_bins.items()))
    print(f"theory empty=single=e^-1={math.exp(-1):.5f}")


if __name__ == "__main__":
    main()
