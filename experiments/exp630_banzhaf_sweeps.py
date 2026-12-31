#!/usr/bin/env python3
"""exp630 follow-up: quota and weight sweeps for one large voter + unit voters.
Reuses exact DP from exp629 (independent reimplementation for cross-check
of the structured case via binomial sums)."""
import math
from math import comb


def binom_pmf(n, k):
    return comb(n, k) / 2 ** n if 0 <= k <= n else 0.0


def large_small(w, m, q):
    """Absolute Banzhaf of the weight-w player and of one unit player,
    by direct binomial sums (independent of exp629 DP)."""
    large = sum(binom_pmf(m, s) for s in range(m + 1) if s < q <= s + w)
    small = 0.5 * binom_pmf(m - 1, q - 1 - w) + 0.5 * binom_pmf(m - 1, q - 1)
    norm_large = large / (large + m * small) if large + m * small > 0 else 0.0
    return large, small, norm_large


def shapley_large(w, m, q):
    """Large player pivotal iff unit voters before it k satisfy q-w<=k<q,
    k uniform on 0..m."""
    cnt = sum(1 for k in range(m + 1) if q - w <= k < q)
    return cnt / (m + 1)


def main():
    print("quota sweep 40+60x1:")
    for q in [35, 40, 41, 45, 51, 55, 60, 62, 64, 65, 66, 67, 70, 75, 80, 85, 90, 95, 100]:
        large, small, norm = large_small(40, 60, q)
        print(f"  q={q} norm_large={norm:.6f} abs_large={large:.6g} "
              f"abs_small={small:.6g} shapley_large={shapley_large(40,60,q):.6f}")
    print("weight sweep w+1x(100-w) q51:")
    for w in [5, 10, 15, 20, 25, 30, 35, 40, 45, 49, 50, 51]:
        large, small, norm = large_small(w, 100 - w, 51)
        print(f"  w={w} norm_large={norm:.6f} abs_large={large:.6g} "
              f"abs_small={small:.6g} shapley_large={shapley_large(w,100-w,51):.6f} "
              f"weight_share={w/100:.2f}")
    # duality check q <-> 101-q for normalized index
    for q in [41, 45, 51]:
        a = large_small(40, 60, q)[2]
        b = large_small(40, 60, 101 - q)[2]
        print(f"duality q={q} vs {101-q}: {a:.9f} vs {b:.9f} diff={abs(a-b):.3g}")


if __name__ == "__main__":
    main()
