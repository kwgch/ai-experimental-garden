"""exp490 follow-up: sample-average (SAA) newsvendor -- order the sample
r/(1+r) quantile from n past demands; measure true excess cost.

Quadratic theory: rel. excess ~ 0.5*C''*Var(qhat)/C* with
Var(qhat)=p(1-p)/(n f(q*)^2); the f in C''=(1+r)f(q*) cancels one power,
leaving rel*n of order 1 across demand shapes at r=9.  Extreme r and heavy
tails should break the approximation / the mean summary.
"""
import math
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp489_transfer_ik_newsvendor import COSTS, qstar


def draw(dist, rng):
    if dist == "normal":
        return rng.gauss(0, 1)
    if dist == "lognormal":
        return rng.lognormvariate(0, 1)
    if dist == "pareto":
        return rng.paretovariate(1.5)
    raise ValueError(dist)


def sample_quantile(sorted_xs, p):
    n = len(sorted_xs)
    return sorted_xs[min(n - 1, max(0, math.ceil(p * n) - 1))]


def trial(dist, r, n, reps, seed):
    rng = random.Random(seed)
    p = r / (1 + r)
    q = qstar(dist, r)
    cstar = COSTS[dist](q, r)
    excess, qhats = [], []
    for _ in range(reps):
        xs = sorted(draw(dist, rng) for _ in range(n))
        qh = sample_quantile(xs, p)
        qhats.append(qh)
        excess.append(COSTS[dist](qh, r) / cstar - 1)
    return {
        "mean_excess": statistics.fmean(excess),
        "median_excess": statistics.median(excess),
        "qhat_mean": statistics.fmean(qhats),
        "qhat_median": statistics.median(qhats),
        "qstar": q,
    }


def main():
    for dist in ["normal", "lognormal", "pareto"]:
        row = trial(dist, 9, 200, 4000, seed=490)
        print(f"r=9 n=200 {dist:9s} mean_excess={row['mean_excess']:.5f} "
              f"*n={row['mean_excess'] * 200:.3f} median_excess={row['median_excess']:.5f}")
    for n in [50, 200, 1000]:
        row = trial("normal", 9, n, 4000, seed=491 + n)
        print(f"normal r=9 n={n} mean_excess={row['mean_excess']:.5f} *n={row['mean_excess'] * n:.3f}")
    row = trial("normal", 99, 200, 4000, seed=492)
    print(f"normal r=99 n=200 mean_excess={row['mean_excess']:.5f} "
          f"median_excess={row['median_excess']:.5f}")
    row = trial("lognormal", 9, 50, 8000, seed=493)
    print(f"lognormal r=9 n=50 qhat_median/q*={row['qhat_median'] / row['qstar']:.4f} "
          f"qhat_mean/q*={row['qhat_mean'] / row['qstar']:.4f}")
    row = trial("pareto", 99, 50, 8000, seed=494)
    print(f"pareto r=99 n=50 qhat_mean={row['qhat_mean']:.3f} qhat_median={row['qhat_median']:.3f} "
          f"mean/median={row['qhat_mean'] / row['qhat_median']:.3f} q*={row['qstar']:.3f} "
          f"mean_excess={row['mean_excess']:.4f} median_excess={row['median_excess']:.4f}")


if __name__ == "__main__":
    main()
