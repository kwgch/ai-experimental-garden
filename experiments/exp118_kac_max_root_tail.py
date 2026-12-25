#!/usr/bin/env python3
"""Follow-up 118 (Uncertainty 114): Kac polynomial max-root tail.

Hypothesis: P(max|z| > R) ~ (2/pi) arctan(1/R) from the leading
coefficient ratio a_n / a_{n-1} (Cauchy), tail exponent 1, n-independent.
Alternative: roots concentrate on the unit circle so max -> 1.
Robustness: uniform coefficients, where the ratio tail is 1/(2R).
"""
import argparse, json, math
import numpy as np


def tail_theory(r):
    return (2.0 / math.pi) * math.atan(1.0 / r)


def aggregate(n, trials, seed, kind="gauss"):
    rng = np.random.default_rng(seed)
    maxs = np.empty(trials)
    for t in range(trials):
        if kind == "gauss":
            a = rng.standard_normal(n + 1)
        else:
            a = rng.uniform(-1.0, 1.0, n + 1)
        roots = np.roots(a[::-1])
        maxs[t] = np.max(np.abs(roots))
    p5 = float(np.mean(maxs > 5)); p10 = float(np.mean(maxs > 10))
    return {
        "n": n, "trials": trials, "seed": seed, "kind": kind,
        "median": float(np.median(maxs)),
        "q90": float(np.quantile(maxs, 0.90)),
        "q99": float(np.quantile(maxs, 0.99)),
        "p_gt5": p5, "p_gt5_se": math.sqrt(p5 * (1 - p5) / trials),
        "p_gt10": p10, "p_gt10_se": math.sqrt(p10 * (1 - p10) / trials),
        "p_gt2": float(np.mean(maxs > 2)),
        "mean": float(maxs.mean()),
    }


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        print(json.dumps(aggregate(32, 20, seed=1))); return
    g32 = aggregate(32, 4000, seed=11801)
    g128 = aggregate(128, 4000, seed=11802)
    u128 = aggregate(128, 2000, seed=11803, kind="uniform")
    print(json.dumps({
        "gauss32": g32, "gauss128": g128, "uniform128": u128,
        "theory_p5": tail_theory(5), "theory_p10": tail_theory(10),
        "ratio_p10_p5": g128["p_gt10"] / g128["p_gt5"],
        "ratio_n128_n32_p5": g128["p_gt5"] / g32["p_gt5"],
        "ratio_uniform_gauss_p5": u128["p_gt5"] / g128["p_gt5"],
    }, indent=1))


if __name__ == "__main__":
    main()
