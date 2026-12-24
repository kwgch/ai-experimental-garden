#!/usr/bin/env python3
"""Independent broken-stick reproduction; print Markdown results."""

import math
import random
import statistics
from fractions import Fraction


def mean_se(values):
    return statistics.mean(values), statistics.stdev(values) / math.sqrt(len(values))


def pair(values):
    mean, se = mean_se(values)
    return f"{mean:.7f} ± {se:.7f}"


def pieces(kind, m, rng):
    if kind == "cuts":
        cuts = [0.0] + sorted(rng.random() for _ in range(m - 1)) + [1.0]
        return [cuts[i + 1] - cuts[i] for i in range(m)]
    if kind in ("uniform", "exponential"):
        if kind == "uniform":
            raw = [rng.random() for _ in range(m)]
        else:
            raw = [-math.log1p(-rng.random()) for _ in range(m)]
        total = sum(raw)
        if total == 0:
            return [1 / m] * m
        return [x / total for x in raw]
    parts = [1.0]
    for _ in range(m - 1):
        i = rng.randrange(len(parts))
        p = parts[i]
        u = rng.random()
        parts[i] = p * u
        parts.append(p * (1 - u))
    return parts


def run(kind, m, n, seed):
    rng = random.Random(seed)
    maxima, minima = [], []
    for _ in range(n):
        sample = pieces(kind, m, rng)
        maxima.append(max(sample))
        minima.append(min(sample))
    p = sum(x > 0.5 for x in maxima) / n
    median = statistics.median(maxima)
    size = n // 100
    medians = [statistics.median(maxima[i*size:(i+1)*size]) for i in range(100)]
    sds = [statistics.stdev(maxima[i*size:(i+1)*size]) for i in range(100)]
    return maxima, minima, p, median, statistics.stdev(medians) / 10, statistics.stdev(sds) / 10


def cdf(m, x):
    return sum((-1) ** k * math.comb(m, k) * max(Fraction(0), 1 - k*x) ** (m-1)
               for k in range(m + 1))


def main():
    print("## Experiment 040: broken stick\n")
    print("Python standard library; independent `random.Random` (MT19937) seed per condition. In trial order, cuts and normalized generators draw m−1 or m uniforms respectively; exponentials use −log(1−U). Sequential draws `randrange(current piece count)` then one uniform per split; replace the chosen piece in place and append the other. A zero normalization sum is replaced by equal pieces; ties are retained. The median averages the middle pair. SD uses ddof=1. Mean SE is sample SD/sqrt(n); probability SE is sqrt(p(1−p)/n); median and SD SEs are the SD of 100 equal consecutive batch estimates divided by sqrt(100).")
    harmonic = sum((Fraction(1, k) for k in range(1, 11)), Fraction())
    print("\nExact cuts theory: uniform spacings on the simplex. Inclusion–exclusion gives F(max≤x) = Σ_k (−1)^k C(m,k) max(1−kx,0)^(m−1); integrating its tail gives E[max]=H_m/m, while the shifted simplex gives E[min]=1/m².")
    print(f"\nE[max] = {harmonic / 10} = {float(harmonic / 10):.12f}; E[min] = 1/100 = 0.010000000000; P(max>0.5) = {float(1-cdf(10, Fraction(1, 2))):.12f}; F(0.27) = {float(cdf(10, Fraction(27, 100))):.12f}; F(0.28) = {float(cdf(10, Fraction(28, 100))):.12f}.")
    print("\n| m | Generator | n | Seed | mean max ± SE | SD max ± SE | median max ± SE | P(max>0.5) ± SE | mean min ± SE |")
    print("|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    conditions = [(10, k, 200000) for k in ("cuts", "uniform", "exponential", "sequential")]
    conditions += [(m, k, 100000) for m in (3, 30) for k in ("cuts", "uniform", "sequential")]
    for seed, (m, kind, n) in enumerate(conditions, 4001):
        maxima, minima, p, median, med_se, sd_se = run(kind, m, n, seed)
        print(f"| {m} | {kind} | {n} | {seed} | {pair(maxima)} | {statistics.stdev(maxima):.7f} ± {sd_se:.7f} | {median:.7f} ± {med_se:.7f} | {p:.7f} ± {math.sqrt(p*(1-p)/n):.7f} | {pair(minima)} |")


if __name__ == "__main__":
    main()
