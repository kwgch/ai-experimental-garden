#!/usr/bin/env python3
"""Follow-up 110 (Uncertainty 112): shape of Wigner top gap distribution.

exp107 found mean gap * n^(1/6) ~ 2.11 stable in n. Here: median, sd/mean,
q90/mean, P(small gap), second gap, n-scaling, uniform-entry robustness.
Alternatives: near-constant gap (sd/mean small), Poisson points (exponential
gap, no repulsion at 0), different scaling exponent.
"""
import argparse, json, math
import numpy as np

def make_matrix(n, rng, kind):
    if kind == "gauss":
        x = rng.standard_normal((n, n))
    elif kind == "uniform":
        x = rng.uniform(-math.sqrt(3.0), math.sqrt(3.0), size=(n, n))
    else:
        raise ValueError(kind)
    return (x + x.T) / math.sqrt(2.0)

def aggregate(n, trials, seed, kind="gauss"):
    rng = np.random.default_rng(seed)
    gap = np.empty(trials); gap2 = np.empty(trials)
    for t in range(trials):
        w = np.linalg.eigvalsh(make_matrix(n, rng, kind))
        gap[t] = w[-1] - w[-2]; gap2[t] = w[-2] - w[-3]
    s = n ** (1.0 / 6.0); g = gap * s; g2 = gap2 * s
    return {
        "n": n, "trials": trials, "seed": seed, "kind": kind,
        "gap_mean": float(g.mean()),
        "gap_se": float(g.std(ddof=1) / math.sqrt(trials)),
        "gap_median": float(np.median(g)),
        "gap_sd_over_mean": float(g.std(ddof=1) / g.mean()),
        "gap_q90": float(np.quantile(g, 0.9)),
        "gap_q90_over_mean": float(np.quantile(g, 0.9) / g.mean()),
        "gap_q10": float(np.quantile(g, 0.1)),
        "p_gap_lt_0p2": float(np.mean(g < 0.2)),
        "gap2_mean": float(g2.mean()),
        "gap2_se": float(g2.std(ddof=1) / math.sqrt(trials)),
    }

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        print(json.dumps(aggregate(32, 5, seed=1))); return
    for spec in [(256, 800, 20261226, "gauss"),
                 (1024, 400, 20261227, "gauss"),
                 (1024, 200, 777110, "gauss"),
                 (256, 800, 20261228, "uniform")]:
        print(json.dumps(aggregate(*spec)), flush=True)

if __name__ == "__main__":
    main()
