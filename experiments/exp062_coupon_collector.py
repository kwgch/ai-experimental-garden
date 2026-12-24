#!/usr/bin/env python3
"""Exp062: coupon collector completion - mean vs median, max stage wait,
and a half-probability rare coupon (robustness variant)."""
import math
import random

import numpy as np


def harmonic(n, power=1):
    return sum(1.0 / k ** power for k in range(1, n + 1))


def equal_stages(n, trials, seed):
    """Stage waits are independent Geometric(k/n), k=n..1 remaining."""
    rng = np.random.default_rng(seed)
    ks = np.arange(n - 1, 0, -1)  # first draw always new: wait 1
    p = ks / n
    u = rng.random((trials, n - 1))
    rest = np.floor(np.log1p(-u) / np.log1p(-p)).astype(int) + 1
    return np.hstack([np.ones((trials, 1), dtype=int), rest])


def direct_equal(n, trials, seed):
    """Independent implementation: draw coupons one by one."""
    rng = random.Random(seed)
    totals = []
    for _ in range(trials):
        seen = set()
        t = 0
        while len(seen) < n:
            seen.add(rng.randrange(n))
            t += 1
        totals.append(t)
    return totals


def rare_coupon(n, trials, seed):
    """One coupon with p=0.005, others share 0.995 equally (n=100).

    Poisson embedding: first-arrival times are independent Exp(p_i);
    argmax gives the last coupon exactly, and E[max] equals the mean
    discrete completion count (total event rate 1, Wald)."""
    rng = np.random.default_rng(seed)
    p = np.full(n, 0.995 / (n - 1))
    p[0] = 0.005
    first = rng.exponential(1.0 / p, size=(trials, n))
    last = np.argmax(first, axis=1)
    completion = np.max(first, axis=1)
    return float(np.mean(last == 0)), float(np.mean(completion)), \
        float(np.std(completion) / math.sqrt(trials))


def summarize(n=100, trials=40000, seed=6201):
    waits = equal_stages(n, trials, seed)
    total = waits.sum(axis=1)
    max_wait = waits.max(axis=1)
    last_wait = waits[:, -1]
    return {
        "mean": float(total.mean()),
        "mean_se": float(total.std(ddof=1) / math.sqrt(trials)),
        "median": float(np.median(total)),
        "sd": float(total.std(ddof=1)),
        "p_le_461": float(np.mean(total <= 461)),
        "p_le_461_se": float(math.sqrt(0.37 * 0.63 / trials)),
        "max_wait_mean": float(max_wait.mean()),
        "max_wait_se": float(max_wait.std(ddof=1) / math.sqrt(trials)),
        "last_wait_mean": float(last_wait.mean()),
        "last_frac_mean": float(np.mean(last_wait / total)),
        "theory_mean": n * harmonic(n),
        "theory_sd": math.sqrt(n * n * harmonic(n, 2) - n * harmonic(n)),
    }


def main():
    for seed in (6201, 6202):
        s = summarize(seed=seed)
        print("seed", seed, {k: round(v, 4) for k, v in s.items()})
    direct = direct_equal(100, 3000, 6203)
    print("direct mean", round(sum(direct) / len(direct), 2),
          "se", round(126 / math.sqrt(len(direct)), 2))
    for seed in (6211, 6212):
        p_last, mean_c, se_c = rare_coupon(100, 40000, seed)
        print("rare seed", seed, "P(rare last)", round(p_last, 4),
              "mean completion", round(mean_c, 2), "se", round(se_c, 2))


if __name__ == "__main__":
    main()
