"""exp746: follow-up sweep for exp745 (Benford, transfer K x D).

Truncated log-uniform width w (decades), lognormal sigma sweep, Pareto xmin
shift, multiplicative random walk convergence, linear-uniform width, and
exponential scale dependence. Exact decade sums where possible.
"""
import math
import random
import statistics
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp745_benford import (BENFORD, tv, mean_digit, median_digit,
                            exp_probs, pareto_probs, lognormal_probs,
                            leading_digit, report)


def truncated_loguniform_probs(w):
    """X log-uniform on [1, 10^w]; analytic decade-segment overlap."""
    p = []
    for d in range(1, 10):
        a, b = math.log10(d), math.log10(d + 1)
        total, k = 0.0, 0
        while a + k < w:
            total += max(0.0, min(b + k, w) - (a + k))
            k += 1
        p.append(total / w)
    return p


def linear_uniform_probs(w):
    """X uniform on [0, 10^w]: each leading digit gets equal mass (exact)."""
    return [1 / 9] * 9


def walk_tv(steps, step_sd=0.1, reps=200000, seed=746):
    """Multiplicative walk: log10 X = sum of N(0, step_sd^2) increments.
    Exact via lognormal with sigma_ln = step_sd*ln10*sqrt(steps); sim check
    at the largest step count is done by caller if desired."""
    sigma_ln = step_sd * math.log(10) * math.sqrt(steps)
    p = lognormal_probs(sigma_ln)
    return p, tv(p)


def main():
    for w in (0.5, 1, 1.5, 2, 2.5, 3, 5):
        report(f"trunc_loguniform_w{w}", truncated_loguniform_probs(w))
    for sigma in (0.25, 0.5, 1.0, 1.5, 2.0):
        report(f"lognormal_sigma{sigma}", lognormal_probs(sigma))
    for xmin in (1.0, math.sqrt(10), 10.0):
        report(f"pareto_alpha1_xmin{xmin:.3f}", pareto_probs(1.0, xmin))
    for steps in (1, 10, 25, 100, 400):
        p, t = walk_tv(steps)
        print(f"walk steps={steps}: P1={p[0]:.4f} P9={p[8]:.4f} TVben={t:.6f} "
              f"mean_digit={mean_digit(p):.4f} median_digit={median_digit(p)}")
    # sim check of walk at 100 steps
    rng = random.Random(746)
    counts = [0] * 9
    reps = 200000
    for _ in range(reps):
        log10x = rng.gauss(0, 0.1 * math.sqrt(100))
        counts[leading_digit(10 ** log10x) - 1] += 1
    p = [c / reps for c in counts]
    report("walk100_sim", p)
    for w in (1, 2, 3, 4):
        report(f"linear_uniform_w{w}", linear_uniform_probs(w))
    for mean in (0.1, 1.0, 3.0, 10.0, 100.0):
        report(f"exponential_mean{mean}", exp_probs(mean))


if __name__ == "__main__":
    main()
