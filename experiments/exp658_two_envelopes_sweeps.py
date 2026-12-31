#!/usr/bin/env python3
"""exp658 follow-up: r threshold, continuous alpha prior, M sweep,
truncated-mean growth, optimal edge-aware policy."""
import math
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from exp657_two_envelopes import sim_geometric, sim_uniform, exact_uniform


def cond_ev_ratio_alpha(alpha):
    # Corrected after prediction 4430 missed: the larger-side density at a
    # is f(a/2)/2 * (1/2) -- the Jacobian of a=2x -- so the weight ratio is
    # 2^(alpha-1), not 2^alpha. Neutral at alpha=2, not alpha=1.
    t = 2 ** (alpha - 1)
    return (2 + 0.5 * t) / (1 + t)


def sim_alpha(alpha, reps=400000, seed=660):
    rng = random.Random(seed)
    lo, hi = 1.0, 1024.0
    ratios = []
    for _ in range(reps):
        u = rng.random()
        if abs(alpha - 1) < 1e-12:
            x = lo * (hi / lo) ** u
        else:
            e = 1 - alpha
            x = (lo ** e + u * (hi ** e - lo ** e)) ** (1 / e)
        seen_small = rng.random() < 0.5
        a = x if seen_small else 2 * x
        other = 2 * x if seen_small else x
        if 4 <= a <= 256:
            ratios.append(other / a)
    return statistics.fmean(ratios), len(ratios)


def truncated_ex(r, cap):
    return (1 - r) * sum((2 * r) ** k for k in range(cap + 1)) / (1 - r ** (cap + 1))


def sim_optimal(M=10, reps=400000, seed=661):
    rng = random.Random(seed)
    gains = []
    for _ in range(reps):
        K = rng.randrange(M + 1)
        X = 2 ** K
        seen_small = rng.random() < 0.5
        a = X if seen_small else 2 * X
        if a == 2 ** (M + 1):
            gains.append(0)  # stay at max edge
        else:
            gains.append(X if seen_small else -X)
    return statistics.fmean(gains), statistics.pstdev(gains)


def main():
    for r in (0.45, 0.55):
        print(f"r={r}: sim cond gain/a={sim_geometric(r, seed=662)} "
              f"exact={(2*r-1)/(2*(1+r)):.6f}", flush=True)
    for alpha in (0.0, 1.0, 2.0):
        print(f"alpha={alpha}: sim EV ratio={sim_alpha(alpha)} "
              f"exact={cond_ev_ratio_alpha(alpha):.6f}", flush=True)
    for M in (5, 15):
        s = sim_uniform(M=M, seed=663)
        print(f"M={M}: sim sd={s['sd']:.2f} p_max_edge={s['p_max_edge']:.5f} "
              f"interior={s['interior_gain_ratio']:.4f} exact={exact_uniform(M)}",
              flush=True)
    for r in (0.6, 0.4):
        e10, e20 = truncated_ex(r, 10), truncated_ex(r, 20)
        print(f"truncated EX r={r}: cap10={e10:.4f} cap20={e20:.4f} ratio={e20/e10:.4f}")
    print("optimal policy mean,sd:", sim_optimal(), "exact mean", 1024 / 22)


if __name__ == "__main__":
    main()
