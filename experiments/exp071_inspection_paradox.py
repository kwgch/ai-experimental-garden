#!/usr/bin/env python3
"""Experiment 071: inspection paradox -- mean wait vs headway variability.

Random arrival into a renewal process with headway H (mean 10).
Length-biased sampling: the interval containing a random time is picked
with probability proportional to its length, then position is uniform.
E[wait] = E[H^2] / (2 E[H]) = 5 * (1 + CV^2).

Sampling: draw H from the length-biased distribution directly.
- deterministic 10: H_lb = 10
- exponential mean 10: H_lb ~ Gamma(shape=2, scale=10)
- lognormal(mu, sigma): H_lb ~ lognormal(mu + sigma^2, sigma)
- two-point {1, 19} p=1/2: H_lb = 19 w.p. 0.95, 1 w.p. 0.05
Wait = U * H_lb with U ~ Uniform(0,1) (residual life; by symmetry the
forward recurrence time has the same law as U*H_lb).
"""
import math
import random
import statistics

MEAN = 10.0


def length_biased_sampler(kind, rng):
    if kind == "deterministic":
        return lambda: MEAN
    if kind == "exponential":
        return lambda: rng.gammavariate(2.0, MEAN)
    if kind.startswith("lognormal"):
        sigma = float(kind.split("_")[1])
        mu = math.log(MEAN) - sigma * sigma / 2.0
        mu_lb = mu + sigma * sigma
        return lambda: rng.lognormvariate(mu_lb, sigma)
    if kind == "twopoint":
        return lambda: 19.0 if rng.random() < 0.95 else 1.0
    raise ValueError(kind)


def theoretical_mean_wait(kind):
    if kind == "deterministic":
        cv2 = 0.0
    elif kind == "exponential":
        cv2 = 1.0
    elif kind.startswith("lognormal"):
        sigma = float(kind.split("_")[1])
        cv2 = math.exp(sigma * sigma) - 1.0
    elif kind == "twopoint":
        cv2 = ((1.0 + 361.0) / 2.0) / 100.0 - 1.0
    else:
        raise ValueError(kind)
    return 0.5 * MEAN * (1.0 + cv2)


def simulate(kind, n, seed):
    rng = random.Random(seed)
    draw = length_biased_sampler(kind, rng)
    waits = [rng.random() * draw() for _ in range(n)]
    mean = statistics.fmean(waits)
    sd = statistics.pstdev(waits)
    waits_sorted = sorted(waits)
    median = waits_sorted[n // 2]
    p_gt10 = sum(1 for w in waits if w > 10.0) / n
    return {
        "kind": kind, "n": n, "mean": mean, "se": sd / math.sqrt(n),
        "sd": sd, "median": median, "p_gt10": p_gt10,
        "theory": theoretical_mean_wait(kind),
    }


def main():
    kinds = ["deterministic", "exponential", "lognormal_1.0",
             "lognormal_1.5", "twopoint"]
    for kind in kinds:
        r = simulate(kind, 1_000_000, seed=20261225)
        r2 = simulate(kind, 200_000, seed=777)
        print(f"{kind:16s} mean={r['mean']:.4f} se={r['se']:.4f} "
              f"theory={r['theory']:.4f} median={r['median']:.4f} "
              f"p_gt10={r['p_gt10']:.4f} sd={r['sd']:.3f} "
              f"seed2_mean={r2['mean']:.4f}")


if __name__ == "__main__":
    main()
