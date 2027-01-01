#!/usr/bin/env python3
"""exp744 追試: 間隔スケーリングの n 掃引・reps 掃引・theta/alpha 掃引。"""
import math
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp743_circle_spacings import (gem_max, harmonic, spacings_dirichlet,
                                     spacings_uniform)


def sweep_n(n, reps, rng):
    maxs, mins, counts5 = [], [], []
    for _ in range(reps):
        sp = spacings_uniform(n, rng)
        maxs.append(max(sp)); mins.append(min(sp))
        counts5.append(sum(1 for x in sp if x > 5.0 / n))
    print(f"n={n} reps={reps} max_mean*n={statistics.fmean(maxs)*n:.4f} "
          f"H_n={harmonic(n):.4f} max_median*n={statistics.median(maxs)*n:.4f} "
          f"min_median*n^2={statistics.median(mins)*n*n:.4f} "
          f"min_mean*n^2={statistics.fmean(mins)*n*n:.4f} "
          f"count5_mean={statistics.fmean(counts5):.4f} "
          f"theory={n*(1-5.0/n)**(n-1):.4f}")


def main():
    rng = random.Random(744)
    sweep_n(10, 200000, rng)
    sweep_n(1000, 50000, rng)
    sweep_n(10000, 20000, rng)

    # reps sweep for max/min ratio at n=100 (nested stream)
    ratios = []
    for _ in range(200000):
        sp = spacings_uniform(100, rng)
        ratios.append(max(sp) / min(sp))
    for r in (2000, 20000, 200000):
        sub = ratios[:r]
        print(f"ratio reps={r} mean={statistics.fmean(sub):.1f} "
              f"median={statistics.median(sub):.1f}")

    for theta in (0.5, 5.0):
        g = [gem_max(theta, rng) for _ in range(20000)]
        print(f"gem theta={theta} max_mean={statistics.fmean(g):.4f} "
              f"median={statistics.median(g):.4f}")

    for alpha in (0.5, 2.0):
        mx = [max(spacings_dirichlet(100, alpha, rng)) for _ in range(50000)]
        print(f"alpha={alpha} max_mean={statistics.fmean(mx):.6f}")


if __name__ == "__main__":
    main()
