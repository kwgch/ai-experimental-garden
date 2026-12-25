#!/usr/bin/env python3
"""Follow-up 101 (Uncertainty102): Gale-Shapley correlation reversal.

exp099 found rho* (recv/prop rank ratio = 1) at 0.151/0.138/0.126 for
n=128/256/512 under a Gaussian common-component model, with rho*ln n
rising.  Here: rho* at n=1024/2048, and an alternative correlation
model -- each proposer copies a common ordering with probability alpha,
else independent -- to test whether the crossing is a property of the
correlation strength (Kendall tau) or of the model's shape.
"""
import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "exp096_gale_shapley",
    Path(__file__).resolve().parent / "exp096_gale_shapley.py")
_exp096 = importlib.util.module_from_spec(_spec)
sys.modules["exp096_gale_shapley"] = _exp096
_spec.loader.exec_module(_exp096)
simulate = _exp096.simulate
trial_metrics = _exp096.trial_metrics
ranks_from_scores = _exp096.ranks_from_scores


def crossing(xs, ratios):
    """x where log(ratio) crosses 0, by linear interpolation."""
    for (x0, v0), (x1, v1) in zip(zip(xs, ratios), zip(xs[1:], ratios[1:])):
        if v0 >= 1.0 >= v1:
            a, b = math.log(v0), math.log(v1)
            return x0 + (x1 - x0) * a / (a - b)
    return None


def rho_sweep(n, trials, seed, rhos=(0.0, 0.05, 0.1, 0.15, 0.2)):
    rows = [simulate(n, trials, seed + i, rho=r) for i, r in enumerate(rhos)]
    ratios = [r["ratio_recv_prop"] for r in rows]
    return {"kind": "rho_sweep", "n": n, "trials": trials,
            "rhos": list(rhos), "ratios": ratios,
            "prop_means": [r["prop_mean"] for r in rows],
            "recv_means": [r["recv_mean"] for r in rows],
            "rho_star": crossing(list(rhos), ratios)}


def simulate_copy(n, trials, seed, alpha):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(trials):
        common = rng.permutation(n)
        copy_mask = rng.random(n) < alpha
        prefs = np.argsort(-rng.random((n, n)), axis=1)
        prefs[copy_mask] = common
        recv_rank = ranks_from_scores(rng.random((n, n)))
        rows.append(trial_metrics(prefs.tolist(), recv_rank))
    out = {"n": n, "trials": trials, "seed": seed, "alpha": alpha}
    for key in rows[0]:
        vals = [r[key] for r in rows]
        mean = sum(vals) / trials
        var = sum((v - mean) ** 2 for v in vals) / (trials - 1)
        out[key] = mean
        out[key + "_se"] = math.sqrt(var / trials)
    out["ratio_recv_prop"] = out["recv_mean"] / out["prop_mean"]
    return out


def copy_sweep(n, trials, seed, alphas=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5)):
    rows = [simulate_copy(n, trials, seed + i, a)
            for i, a in enumerate(alphas)]
    ratios = [r["ratio_recv_prop"] for r in rows]
    return {"kind": "copy_sweep", "n": n, "trials": trials,
            "alphas": list(alphas), "ratios": ratios,
            "prop_means": [r["prop_mean"] for r in rows],
            "recv_means": [r["recv_mean"] for r in rows],
            "alpha_star": crossing(list(alphas), ratios)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        print(json.dumps(rho_sweep(64, 5, seed=10)))
        print(json.dumps(copy_sweep(64, 5, seed=20)))
        return
    print(json.dumps(rho_sweep(1024, 48, seed=20261281)), flush=True)
    print(json.dumps(rho_sweep(2048, 24, seed=20261291)), flush=True)
    r = simulate(512, 60, seed=20261301, rho=0.2)
    r["kind"] = "n512_rho02"
    print(json.dumps(r), flush=True)
    print(json.dumps(copy_sweep(512, 60, seed=20261311)), flush=True)
    r = simulate(1024, 48, seed=777102, rho=0.1)
    r["kind"] = "n1024_rho01_alt_seed"
    print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
