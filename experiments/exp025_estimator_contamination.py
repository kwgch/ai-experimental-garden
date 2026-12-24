#!/usr/bin/env python3
"""Experiment 025: estimator ranking under contamination, by metric.

Samples of n=51 from (1-eps) N(0,1) + eps N(0,100). Estimators: mean,
median, 10% trimmed mean (drop 5 from each side). Metrics: MSE, MAE,
q90 of absolute error (true location 0). Question: does the ranking,
and the contamination level where it flips, depend on the metric?
Anchors: mean MSE = (1+99 eps)/n exactly; clean median/mean MSE ratio
-> pi/2 asymptotically.
"""
import math
import random

N = 51
TRIM = 5
EPS_GRID = [0.0, 0.002, 0.005, 0.01, 0.03, 0.1, 0.3]
REPS = 25000
ESTIMATORS = ("mean", "median", "trim")


def estimators(sample):
    s = sorted(sample)
    n = len(s)
    return {
        "mean": sum(s) / n,
        "median": s[n // 2],
        "trim": sum(s[TRIM:n - TRIM]) / (n - 2 * TRIM),
    }


def quantile(sorted_xs, q):
    idx = min(len(sorted_xs) - 1, int(q * len(sorted_xs)))
    return sorted_xs[idx]


def run(eps_grid=EPS_GRID, reps=REPS, seed=42, n=N):
    rng = random.Random(seed)
    out = {}
    for eps in eps_grid:
        sq = {k: 0.0 for k in ESTIMATORS}
        ab = {k: [] for k in ESTIMATORS}
        for _ in range(reps):
            sample = [
                rng.gauss(0.0, 10.0) if rng.random() < eps
                else rng.gauss(0.0, 1.0)
                for _ in range(n)
            ]
            est = estimators(sample)
            for k in ESTIMATORS:
                sq[k] += est[k] ** 2
                ab[k].append(abs(est[k]))
        row = {}
        for k in ESTIMATORS:
            a = sorted(ab[k])
            row[k] = {
                "mse": sq[k] / reps,
                "mae": sum(a) / reps,
                "q90": quantile(a, 0.90),
            }
        out[eps] = row
    return out


def crossover(eps_grid, ratios):
    """First eps where ratio crosses 1 downward, log-interpolated."""
    for (e0, r0), (e1, r1) in zip(zip(eps_grid, ratios),
                                  zip(eps_grid[1:], ratios[1:])):
        if r0 >= 1.0 > r1:
            if e0 == 0.0:
                return e1  # bracket starts at 0; report upper end
            t = (math.log(r0)) / (math.log(r0) - math.log(r1))
            return math.exp(math.log(e0) + t * (math.log(e1) - math.log(e0)))
    return None


def main():
    results = {seed: run(seed=seed) for seed in (42, 1234)}
    for eps in EPS_GRID:
        print(f"eps={eps}")
        for k in ESTIMATORS:
            cells = []
            for seed in (42, 1234):
                r = results[seed][eps][k]
                cells.append(f"MSE {r['mse']:.5f} MAE {r['mae']:.4f} "
                             f"q90 {r['q90']:.4f}")
            print(f"  {k:7s} " + " | ".join(cells))
        for num, den in (("median", "mean"), ("trim", "mean"),
                         ("trim", "median")):
            for metric in ("mse", "mae"):
                ratios = [results[s][eps][num][metric]
                          / results[s][eps][den][metric]
                          for s in (42, 1234)]
                print(f"  {num}/{den} {metric}: "
                      + " ".join(f"{r:.3f}" for r in ratios))
    for metric in ("mse", "mae"):
        for seed in (42, 1234):
            ratios = [results[seed][eps]["median"][metric]
                      / results[seed][eps]["mean"][metric]
                      for eps in EPS_GRID]
            print(f"median/mean {metric} crossover eps "
                  f"(seed {seed}): {crossover(EPS_GRID, ratios)}")


if __name__ == "__main__":
    main()
