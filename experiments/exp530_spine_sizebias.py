#!/usr/bin/env python3
"""exp530 follow-up: size-biased ancestors under survival conditioning.

E[Z_1 | survive to T] -> E[X^2]/E[X] = m + sigma^2/m (spine limit):
2 for critical Poisson (var 1), 3 for critical geometric (var 2).
Exact sums over the offspring pmf + rejection simulation at T=20.
"""
import math
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp529_transfer_lf_branching import (extinction_geometric,
                                          extinction_poisson, poisson_table,
                                          draw_poisson)


def cond_z1_mean(dist, T):
    if dist == "poisson":
        q = extinction_poisson(1.0, T - 1)
        surv = 1.0 - extinction_poisson(1.0, T)
        pmf = lambda k: math.exp(-1.0) / math.factorial(k)
    else:
        q = extinction_geometric(1.0, T - 1)
        surv = 1.0 - extinction_geometric(1.0, T)
        pmf = lambda k: 0.5 ** (k + 1)
    mean_surv = sum(k * pmf(k) * (1.0 - q ** k) for k in range(80)) / surv
    mean_ext = (1.0 - surv * mean_surv) / (1.0 - surv)
    return surv, mean_surv, mean_ext


def simulate_z1(T, trials, seed):
    rng = random.Random(seed)
    cdf = poisson_table(1.0)
    surv_z1, ext_z1 = [], []
    for _ in range(trials):
        z1 = draw_poisson(rng, cdf)
        z = z1
        for _gen in range(T - 1):
            if z == 0:
                break
            z = sum(draw_poisson(rng, cdf) for _ in range(z))
            if z > 20000:
                break
        (surv_z1 if z > 0 else ext_z1).append(z1)
    return surv_z1, ext_z1


def main():
    for dist, limit in [("poisson", 2.0), ("geometric", 3.0)]:
        for T in [5, 20, 100, 400]:
            surv, ms, me = cond_z1_mean(dist, T)
            print(f"exact {dist} T={T} surv={surv:.6f} "
                  f"E[Z1|surv]={ms:.4f} frac_of_limit={ms/limit:.4f} "
                  f"E[Z1|extinct]={me:.4f} ratio={ms/me:.3f}")
    surv_z1, ext_z1 = simulate_z1(20, 80000, 5301)
    for label, xs in [("surv", surv_z1), ("extinct", ext_z1)]:
        mean = statistics.mean(xs)
        se = statistics.pstdev(xs) / math.sqrt(len(xs))
        print(f"sim poisson T=20 {label} n={len(xs)} E[Z1]={mean:.4f} "
              f"se={se:.4f} median={statistics.median(xs)}")


if __name__ == "__main__":
    main()
