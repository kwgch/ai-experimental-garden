#!/usr/bin/env python3
"""Follow-up to exp553 (transfer J x E knapsack): capacity sweep + v=w collapse.

If the LP-IP gap is set by the boundary (fractional) item, then when density
dispersion collapses (v = w for every item) the gap should collapse to the
subset-sum residual scale (~min weight), far below the independent case.
Capacity sweep checks the threshold-density formula on both branches
(t >= 1 for c < 1/6, t = 3(1/2 - c) for c > 1/6) and the core fraction
(density within +-10% of theoretical t; pdf 1/(2t^2) = 0.30 at c=0.1).
"""
import math
import os
import statistics
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp553_transfer_je_knapsack_gap import ip_dp, lp_solve, SCALE


def theory(c):
    if c < 1 / 6:
        t = math.sqrt(1 / (6 * c))
        return t, 1 / (3 * t)
    t = 3 * (0.5 - c)
    return t, 0.5 - t * t / 6


def run(n, c, instances, seed, equal=False, core=False):
    rng = np.random.default_rng(seed)
    cap = int(round(c * n * SCALE))
    gaps, lp_per_n, cores = [], [], []
    t_theory, _ = theory(c)
    for _ in range(instances):
        w = rng.integers(1, 101, n)
        v = w.copy() if equal else rng.integers(1, 101, n)
        lp, thr, taken = lp_solve(w, v, cap)
        ip = ip_dp(w, v, cap)
        gaps.append((lp - ip) / SCALE)
        lp_per_n.append(lp / SCALE / n)
        if core:
            d = v / w
            cores.append(float(np.mean(np.abs(d - t_theory) <= 0.1 * t_theory)))
    return {
        "gap_mean": statistics.mean(gaps),
        "gap_median": statistics.median(gaps),
        "gap_se": statistics.stdev(gaps) / math.sqrt(len(gaps)),
        "gap_max": max(gaps),
        "lp_per_n": statistics.mean(lp_per_n),
        "core_frac": statistics.mean(cores) if cores else None,
    }


def main():
    for c in [0.02, 0.05, 0.1, 0.2, 0.35]:
        t, lp_c = theory(c)
        r = run(800, c, 150, 55400 + int(c * 1000))
        print(f"c={c:.2f} n=800 inst=150 t_theory={t:.4f} LP/n={r['lp_per_n']:.4f} "
              f"(center {lp_c:.4f}) gap_mean={r['gap_mean']:.4f} "
              f"gap_median={r['gap_median']:.4f} gap_se={r['gap_se']:.4f} gap_max={r['gap_max']:.4f}")
    r = run(1600, 0.1, 100, 55499, core=True)
    print(f"indep n=1600 c=0.10 inst=100 gap_mean={r['gap_mean']:.4f} "
          f"gap_median={r['gap_median']:.4f} core_frac={r['core_frac']:.4f}")
    r = run(1600, 0.1, 200, 55498, equal=True)
    print(f"v=w n=1600 c=0.10 inst=200 gap_mean={r['gap_mean']:.5f} "
          f"gap_median={r['gap_median']:.5f} gap_se={r['gap_se']:.5f} gap_max={r['gap_max']:.4f} "
          f"LP/n={r['lp_per_n']:.4f}")


if __name__ == "__main__":
    main()
