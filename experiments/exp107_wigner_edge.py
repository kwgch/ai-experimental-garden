#!/usr/bin/env python3
"""Experiment 107: Wigner edge -- semicircle bulk vs Tracy-Widom fluctuations.

GOE normalization: off-diagonal variance 1, diagonal variance 2, built as
A = (X + X^T)/sqrt(2) with X entries of variance 1.  Semicircle radius is
2*sqrt(n); lambda_max = 2*sqrt(n) + n^(-1/6) * TW1 in distribution.
Alternatives: independent-max edge (~sqrt(log n)) or CLT edge (sd constant,
skewness 0).  Robustness: uniform entries with the same variance.
"""
import argparse
import json
import math

import numpy as np


def make_matrix(n, rng, kind):
    if kind == "gauss":
        x = rng.standard_normal((n, n))
    elif kind == "uniform":
        x = rng.uniform(-math.sqrt(3.0), math.sqrt(3.0), size=(n, n))
    else:
        raise ValueError(kind)
    return (x + x.T) / math.sqrt(2.0)


def semicircle_tail(a):
    """P(X > a) for X with density sqrt(4-x^2)/(2pi) on [-2, 2]."""
    if a <= -2.0:
        return 1.0
    if a >= 2.0:
        return 0.0
    u = a / 2.0
    return (math.acos(u) - u * math.sqrt(1.0 - u * u)) / math.pi


def aggregate(n, trials, seed, kind="gauss"):
    rng = np.random.default_rng(seed)
    lam_max = np.empty(trials)
    gap = np.empty(trials)
    frac_above = np.empty(trials)
    for t in range(trials):
        w = np.linalg.eigvalsh(make_matrix(n, rng, kind))
        lam_max[t] = w[-1]
        gap[t] = w[-1] - w[-2]
        frac_above[t] = float(np.mean(w > math.sqrt(n)))
    mean = float(lam_max.mean())
    sd = float(lam_max.std(ddof=1))
    skew = float((((lam_max - mean) / sd) ** 3).mean())
    return {
        "n": n, "trials": trials, "seed": seed, "kind": kind,
        "lam_max_mean": mean,
        "lam_max_mean_se": sd / math.sqrt(trials),
        "lam_max_ratio": mean / (2.0 * math.sqrt(n)),
        "lam_max_sd": sd,
        "lam_max_skew": skew,
        "gap_mean": float(gap.mean()),
        "gap_scaled": float(gap.mean() * n ** (1.0 / 6.0)),
        "frac_above_sqrt_n": float(frac_above.mean()),
        "frac_above_se": float(frac_above.std(ddof=1) / math.sqrt(trials)),
        "semicircle_tail_1": semicircle_tail(1.0),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        print(json.dumps(aggregate(32, 5, seed=1)))
        return
    for spec in [(64, 800, 20261225, "gauss"),
                 (256, 600, 20261226, "gauss"),
                 (1024, 200, 20261227, "gauss"),
                 (256, 600, 20261228, "uniform"),
                 (256, 300, 777401, "gauss")]:
        print(json.dumps(aggregate(*spec)), flush=True)


if __name__ == "__main__":
    main()
