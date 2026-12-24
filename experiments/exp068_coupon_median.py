#!/usr/bin/env python3
"""Exp068 (follow-up, Uncertainty71): rare-coupon median vs mean separation.

Exponential embedding as in exp065. Completion CDF is exact in the embedding:
F(t) = (1 - exp(-r t/n)) * (1 - exp(-t (1-r/n)/(n-1)))^(n-1).
Median from CDF root-finding vs MC median (200k trials).
Alternative: median ratio tracks the mean ratio (exp065: r=0.1 mean 2.16x).
Predictions 362-365.
"""
import math
import random
import statistics


def cdf(t, n, r):
    return ((1 - math.exp(-r * t / n))
            * (1 - math.exp(-t * (1 - r / n) / (n - 1))) ** (n - 1))


def cdf_median(n, r):
    lo, hi = 0.0, 100.0 * n / max(r, 0.01)
    for _ in range(100):
        mid = (lo + hi) / 2
        if cdf(mid, n, r) < 0.5:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def simulate(n, r, trials, seed):
    rng = random.Random(seed)
    rate_rare = r / n
    rate_other = (1 - r / n) / (n - 1)
    times = []
    for _ in range(trials):
        t_rare = -math.log(1 - rng.random()) / rate_rare
        u = rng.random()
        t_other = -math.log(1 - u ** (1 / (n - 1))) / rate_other
        times.append(max(t_rare, t_other))
    return statistics.median(times), sum(times) / trials


def main():
    for n, r in [(100, 0.05), (100, 0.1), (100, 0.217), (100, 0.5),
                 (1000, 0.1)]:
        med_mc, mean_mc = simulate(n, r, 200000, seed=20261225)
        eq_med = cdf_median(n, 1.0)
        eq_mean = n * sum(1 / k for k in range(1, n + 1))
        print(f"n={n} r={r} median_mc={med_mc:.1f} median_cdf={cdf_median(n, r):.1f} "
              f"median_ratio={med_mc / eq_med:.4f} mean_ratio={mean_mc / eq_mean:.4f}")


if __name__ == "__main__":
    main()
