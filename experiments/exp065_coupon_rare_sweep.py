#!/usr/bin/env python3
"""Exp065 (follow-up, Uncertainty69): rare-coupon sweep.

One coupon has probability r/n, the other n-1 share the rest.
Exponential embedding: first-arrival times are independent exponentials
with rates equal to the draw probabilities; the last coupon is the max.
Rare time ~ Exp(r/n); max of the others via inverse CDF.
Analytic approximation P(rare last) ~= Gamma(r+1) * (n-1)^-r, plus a
numeric integral of the exact embedding expression (renormalisation
ignored) as an independent check. Predictions 346-350.
"""
import math
import random


def analytic_p(n, r):
    return math.gamma(r + 1) * (n - 1) ** (-r)


def integral_p(n, r, steps=200000):
    """Integral_0^inf r e^{-r y} (1-e^{-y})^{n-1} dy, scaled time y=t/n,
    Simpson on [0, hi]; hi must scale as 1/r or the e^{-ry} tail
    (mass e^{-r*hi}) is truncated -- caught by analytic comparison."""
    hi = max(60.0, 40.0 / r)
    h = hi / steps
    total = 0.0
    for i in range(steps + 1):
        y = i * h
        f = r * math.exp(-r * y) * (1 - math.exp(-y)) ** (n - 1)
        w = 1 if i in (0, steps) else (4 if i % 2 else 2)
        total += w * f
    return total * h / 3


def simulate(n, r, trials, seed):
    rng = random.Random(seed)
    rate_rare = r / n
    rate_other = (1 - r / n) / (n - 1)
    last = 0
    total_max = 0.0
    for _ in range(trials):
        t_rare = -math.log(1 - rng.random()) / rate_rare
        u = rng.random()
        t_other = -math.log(1 - u ** (1 / (n - 1))) / rate_other
        if t_rare > t_other:
            last += 1
        total_max += max(t_rare, t_other)
    p = last / trials
    se = math.sqrt(p * (1 - p) / trials)
    return p, se, total_max / trials


def main():
    trials = 200000
    for n, r in [(100, 0.05), (100, 0.1), (100, 0.217), (100, 0.5),
                 (1000, 0.1)]:
        p, se, mean_max = simulate(n, r, trials, seed=20261225)
        equal_mean = n * sum(1 / k for k in range(1, n + 1))
        print(f"n={n} r={r} P_last={p:.4f} (SE {se:.4f}) "
              f"analytic={analytic_p(n, r):.4f} integral={integral_p(n, r):.4f} "
              f"mean_max={mean_max:.1f} mean_ratio_vs_equal={mean_max / equal_mean:.3f}")


if __name__ == "__main__":
    main()
