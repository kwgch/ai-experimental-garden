#!/usr/bin/env python3
"""Exp130: does the voter domain-gap scaling function collapse in t?
(Uncertainty 132, follow-up of exp128.)

exp128 (N=2000, t=300): med/mean=0.785, q10/mean=0.262, cv=0.775,
P(<0.1m)/P(<0.2m)=0.283 (small-gap CDF exponent beta~1.8, density
vanishing at origin), P(>3m)=0.026 vs exponential 0.0498.
Here t=75/300/1200 with N=1000/2000/4000 (N ~ sqrt(t), so walls per
trial and max-gap/mean stay comparable), pooled gaps scaled by the
pooled mean gap.  Mean vs median kept separate throughout.
"""
import math
import random
import sys

sys.path.insert(0, "/home/hatch/workspace/experimental-garden/experiments")
from exp128_voter_gap_shape import quantile, simulate_signed


def beta_fit(gaps, mean):
    """Slope of log CDF vs log x at x/mean = 0.05..0.4."""
    xs, ys = [], []
    for frac in (0.05, 0.1, 0.2, 0.4):
        p = sum(1 for g in gaps if g < frac * mean) / len(gaps)
        xs.append(math.log(frac))
        ys.append(math.log(max(p, 1e-12)))
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    slope = (sum((x - mx) * (y - my) for x, y in zip(xs, ys))
             / sum((x - mx) ** 2 for x in xs))
    return slope


def run(n, target, trials, seed, label):
    rng = random.Random(seed)
    gaps, max_gaps, walls_per = [], [], []
    for _ in range(trials):
        gs = [g for g, _ in simulate_signed(n, 0.5, target, rng)]
        gaps.extend(gs)
        max_gaps.append(max(gs))
        walls_per.append(len(gs))
    mean = n * trials / sum(walls_per)
    sg = sorted(gaps)
    med = quantile(sg, 0.5)
    q10, q90 = quantile(sg, 0.1), quantile(sg, 0.9)
    cv = math.sqrt(sum((g - mean) ** 2 for g in gaps) / len(gaps)) / mean
    p_lt = lambda x: sum(1 for g in gaps if g < x * mean) / len(gaps)
    p_gt = lambda x: sum(1 for g in gaps if g > x * mean) / len(gaps)
    print(f"[{label}] N={n} t={target} trials={trials} "
          f"walls/trial={sum(walls_per)/trials:.2f} mean_gap={mean:.2f} "
          f"med/mean={med/mean:.4f} q10/mean={q10/mean:.4f} "
          f"q90/mean={q90/mean:.4f} cv={cv:.4f} "
          f"P(<0.1m)={p_lt(0.1):.4f} P(<0.2m)={p_lt(0.2):.4f} "
          f"ratio={p_lt(0.1)/max(p_lt(0.2),1e-9):.4f} "
          f"beta={beta_fit(gaps, mean):.3f} "
          f"P(>3m)={p_gt(3):.4f} P(>4m)={p_gt(4):.4f} "
          f"max/mean={(sum(max_gaps)/trials)/mean:.4f}", flush=True)
    return med / mean


def main():
    smoke = "--smoke" in sys.argv
    scale = 20 if smoke else 1
    run(1000, 75, max(800 // scale, 10), 130075, "t=75")
    run(2000, 300, max(400 // scale, 10), 130300, "t=300")
    run(4000, 1200, max(300 // scale, 10), 130120, "t=1200")


if __name__ == "__main__":
    main()
