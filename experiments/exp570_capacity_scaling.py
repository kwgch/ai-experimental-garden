#!/usr/bin/env python3
"""exp570: follow-up to exp569. Transition width scaling and binary patterns.

Exact Cover widths (alpha where f crosses 0.9 / 0.1) for N=30..480
should shrink as N^-1/2 (binomial width). MC at N=240, alpha=1.9/2.1
checks the formula at larger N. Binary +-1 patterns at N=60, alpha=2
break general position: does the separable fraction move? Teacher
labels at alpha=3 as realizable control.
"""
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp569_perceptron_capacity import cover_fraction, run_condition


def width(n):
    a90 = a10 = None
    for p in range(n, 3 * n + 1):
        f = cover_fraction(p, n)
        if f >= 0.9:
            a90 = p / n
        if f <= 0.1 and a10 is None:
            a10 = p / n
    return a90, a10, a10 - a90


def main():
    for n in [30, 60, 120, 240, 480]:
        a90, a10, w = width(n)
        print(f"exact_width N={n} a90={a90:.3f} a10={a10:.3f} w={w:.3f} "
              f"w*sqrtN={w * math.sqrt(n):.3f}", flush=True)
    for i, alpha in enumerate([1.9, 2.1]):
        frac, ts = run_condition(240, alpha, 80, seed=4000 + i)
        p = int(round(alpha * 240))
        print(f"N240 alpha={alpha} frac={frac:.4f} "
              f"cover={cover_fraction(p, 240):.4f} "
              f"t_median={statistics.median(ts):.4f}", flush=True)
    frac, ts = run_condition(60, 2.0, 120, seed=5000, mode="binary")
    print(f"binary N60 alpha=2.0 frac={frac:.4f} cover_gauss=0.5000 "
          f"t_mean={statistics.mean(ts):.4f} "
          f"t_median={statistics.median(ts):.4f}", flush=True)
    frac, _ = run_condition(60, 3.0, 120, seed=6000, mode="teacher")
    print(f"teacher alpha=3.0 frac={frac:.4f}", flush=True)


if __name__ == "__main__":
    main()
