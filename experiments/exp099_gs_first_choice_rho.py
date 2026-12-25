#!/usr/bin/env python3
"""Follow-up 099 (Uncertainty100): Gale-Shapley first-choice rate and
the preference-correlation reversal point rho*.

Reuses exp096's simulator. Independent preferences: does f*ln n stay
near 0.95 up to n=2048?  Correlated proposer preferences (common
component rho): where does recv_mean/prop_mean cross 1, and does the
crossing move with n?
"""
import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "exp096_gale_shapley",
    Path(__file__).resolve().parent / "exp096_gale_shapley.py")
_exp096 = importlib.util.module_from_spec(_spec)
sys.modules["exp096_gale_shapley"] = _exp096
_spec.loader.exec_module(_exp096)
simulate = _exp096.simulate


def crossing(rhos, ratios):
    """rho where log(ratio) crosses 0, by linear interpolation."""
    for (r0, v0), (r1, v1) in zip(zip(rhos, ratios), zip(rhos[1:], ratios[1:])):
        if v0 >= 1.0 >= v1:
            a, b = math.log(v0), math.log(v1)
            return r0 + (r1 - r0) * a / (a - b)
    return None


def rho_sweep(n, trials, seed):
    rhos = [i / 10 for i in range(10)]
    rows = [simulate(n, trials, seed + i, rho=r) for i, r in enumerate(rhos)]
    ratios = [r["ratio_recv_prop"] for r in rows]
    return {"kind": "rho_sweep", "n": n, "trials": trials,
            "rhos": rhos, "ratios": ratios,
            "prop_means": [r["prop_mean"] for r in rows],
            "recv_means": [r["recv_mean"] for r in rows],
            "rank1_fracs": [r["rank1_frac"] for r in rows],
            "rho_star": crossing(rhos, ratios)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        print(json.dumps(simulate(64, 10, seed=1)))
        print(json.dumps(rho_sweep(64, 5, seed=10)))
        return
    for n, trials, seed in [(128, 400, 20261261), (512, 200, 20261262),
                            (2048, 60, 20261263)]:
        r = simulate(n, trials, seed)
        r["kind"] = "independent"
        r["f_times_ln_n"] = r["rank1_frac"] * math.log(n)
        r["prop_over_ln_n"] = r["prop_mean"] / math.log(n)
        r["recv_times_ln_n_over_n"] = r["recv_mean"] * math.log(n) / n
        print(json.dumps(r), flush=True)
    r = simulate(2048, 30, 777002)  # alt seed
    r["kind"] = "independent_alt_seed"
    r["f_times_ln_n"] = r["rank1_frac"] * math.log(2048)
    print(json.dumps(r), flush=True)
    print(json.dumps(rho_sweep(256, 60, 20261270)), flush=True)
    print(json.dumps(rho_sweep(128, 100, 20261280)), flush=True)
    print(json.dumps(rho_sweep(512, 30, 20261290)), flush=True)


if __name__ == "__main__":
    main()
