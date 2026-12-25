#!/usr/bin/env python3
"""Follow-up 120 (Uncertainty 123): Kac max-root tail correction vs R.

P(max>R) = (2/pi) arctan(1/R) matched at R=5,10 (exp118) but at R=1 it
gives 0.5 while the median max is 1.66. Measure obs/theory ratio at
R=1,2,3,5,10,20 from the same trials; check n-dependence and uniform
coefficients (ratio tail 1/(2R)).
"""
import argparse, json, math
import numpy as np

RS = [1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0]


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
        maxs[t] = np.max(np.abs(np.roots(a[::-1])))
    out = {"n": n, "trials": trials, "seed": seed, "kind": kind,
           "median": float(np.median(maxs))}
    for r in RS:
        p = float(np.mean(maxs > r))
        out[f"p_gt{r:g}"] = p
        out[f"se_gt{r:g}"] = math.sqrt(p * (1 - p) / trials)
        out[f"ratio_gt{r:g}"] = p / tail_theory(r)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        print(json.dumps(aggregate(32, 20, seed=1))); return
    g32 = aggregate(32, 6000, seed=12001)
    g128 = aggregate(128, 6000, seed=12002)
    u128 = aggregate(128, 3000, seed=12003, kind="uniform")
    print(json.dumps({
        "gauss32": g32, "gauss128": g128, "uniform128": u128,
        "theory": {f"R{r:g}": tail_theory(r) for r in RS},
        "diff_p3_n32_n128": g32["p_gt3"] - g128["p_gt3"],
        "ratio_uniform_gauss_p3": u128["p_gt3"] / g128["p_gt3"],
    }, indent=1))


if __name__ == "__main__":
    main()
