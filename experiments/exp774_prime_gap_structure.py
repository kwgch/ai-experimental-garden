#!/usr/bin/env python3
"""exp774: small-gap frequencies, mod-3 classes, lag-1 autocorrelation,
and block-count Pearson residual variance for primes (follow-up to exp773).
"""
import bisect
import math
import random
import statistics

from exp773_prime_gaps import primes_upto, gaps_in


def lag1_autocorr(xs):
    m = statistics.fmean(xs)
    num = sum((a - m) * (b - m) for a, b in zip(xs, xs[1:]))
    den = sum((a - m) ** 2 for a in xs)
    return num / den


def li_diff(a, b, steps=40):
    """Integral_a^b dx/ln x by Simpson (steps even)."""
    h = (b - a) / steps
    s = 1.0 / math.log(a) + 1.0 / math.log(b)
    for i in range(1, steps):
        s += (4 if i % 2 else 2) / math.log(a + i * h)
    return s * h / 3


def block_residual_variance(primes, lo, hi, width):
    residuals = []
    mus = []
    x = lo
    while x < hi:
        y = min(x + width, hi)
        count = bisect.bisect_left(primes, y) - bisect.bisect_left(primes, x)
        mu = li_diff(x, y)
        mus.append(mu)
        residuals.append((count - mu) / math.sqrt(mu))
        x = y
    return statistics.fmean([r * r for r in residuals]), mus


def poisson_count(mu, rng):
    """Exact Poisson via exponential inter-arrivals (mu up to ~700)."""
    t = 0.0
    k = 0
    while True:
        t += rng.expovariate(1.0)
        if t > mu:
            return k
        k += 1


def poisson_residual_variance(mus, rng, reps=20):
    vals = []
    for _ in range(reps):
        vals.append(statistics.fmean(
            [((poisson_count(mu, rng) - mu) / math.sqrt(mu)) ** 2 for mu in mus]))
    return vals


def main():
    primes = primes_upto(10_000_000)
    starts, gaps = gaps_in(primes, 1_000_000, 10_000_000)
    n = len(gaps)
    print(f"n_gaps={n}")
    for g in (2, 4, 6, 8, 10, 12, 14):
        c = sum(1 for x in gaps if x == g)
        print(f"gap{g}: count={c} frac={c/n:.5f}")
    for r in range(3):
        c = sum(1 for x in gaps if x % 3 == r)
        print(f"gap mod3={r}: frac={c/n:.5f}")
    norm = [g / math.log(p) for g, p in zip(gaps, starts)]
    print(f"lag1 autocorr normalized gaps={lag1_autocorr(norm):.5f}")
    print(f"lag1 autocorr raw gaps={lag1_autocorr([float(g) for g in gaps]):.5f}")
    m = statistics.fmean(norm)
    den = sum((a - m) ** 2 for a in norm)
    for lag in (2, 5, 10):
        num = sum((norm[i] - m) * (norm[i + lag] - m)
                  for i in range(len(norm) - lag))
        print(f"lag{lag} autocorr normalized={num/den:.5f}")
    rng = random.Random(20270102)
    for width in (10_000, 1_000):
        var, mus = block_residual_variance(primes, 5_000_000, 10_000_000, width)
        pvals = poisson_residual_variance(mus, rng, reps=20)
        print(f"block width={width} n_blocks={len(mus)} mu_mean={statistics.fmean(mus):.2f} "
              f"pearson_residual_variance={var:.4f} "
              f"poisson_alt median={statistics.median(pvals):.4f} "
              f"range=[{min(pvals):.4f},{max(pvals):.4f}]")


if __name__ == "__main__":
    main()
