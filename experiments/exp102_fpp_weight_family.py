#!/usr/bin/env python3
"""Follow-up 102 (Uncertainty103): what sets the FPP time constant?

All weight distributions have mean 1.  Variance hypothesis: mu ordered
by variance (gamma0.5 var2 < exp var1 < gamma2 var0.5 < uniform var1/3
< weibull2 var0.27).  Small-weight hypothesis: mu ordered by the CDF
near 0 (gamma0.5 ~0.8sqrt(eps) < exp ~eps < uniform 0.5eps <
gamma2 ~2eps^2 < weibull2 ~0.785eps^2).  The discriminating pair is
gamma2 vs uniform: the two hypotheses predict opposite orders.
Reuses exp098's Dijkstra.
"""
import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "exp098_first_passage",
    Path(__file__).resolve().parent / "exp098_first_passage.py")
_exp098 = importlib.util.module_from_spec(_spec)
sys.modules["exp098_first_passage"] = _exp098
_spec.loader.exec_module(_exp098)
dijkstra = _exp098.dijkstra
summarize = _exp098.summarize

WEIBULL_SCALE = 2.0 / math.sqrt(math.pi)


def draw(rng, dist_name, shape):
    if dist_name == "exp":
        return rng.exponential(size=shape)
    if dist_name == "uniform":
        return 2.0 * rng.random(size=shape)
    if dist_name == "gamma2":
        return rng.gamma(2.0, 0.5, size=shape)
    if dist_name == "gamma05":
        return rng.gamma(0.5, 2.0, size=shape)
    if dist_name == "weibull2":
        return WEIBULL_SCALE * rng.weibull(2.0, size=shape)
    raise ValueError(dist_name)


def axis_trial(R, rng, dist_name):
    yh = max(32, R // 2)
    W, H = R + 1, 2 * yh + 1
    hw = draw(rng, dist_name, (W - 1, H)).tolist()
    vw = draw(rng, dist_name, (W, H - 1)).tolist()
    t, _ = dijkstra(hw, vw, W, H, yh, R * H + yh)
    return t


def run(R, trials, seed, dist_name):
    rng = np.random.default_rng(seed)
    ts = [axis_trial(R, rng, dist_name) for _ in range(trials)]
    m, sd, se = summarize(ts)
    return {"kind": "axis", "R": R, "trials": trials, "seed": seed,
            "dist": dist_name, "mean_T": m, "mu": m / R,
            "sd_T": sd, "se_mu": se / R}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        for name in ("exp", "uniform", "gamma2", "gamma05", "weibull2"):
            print(json.dumps(run(16, 5, seed=1, dist_name=name)))
        return
    for i, name in enumerate(
            ("exp", "uniform", "gamma2", "gamma05", "weibull2")):
        print(json.dumps(run(128, 120, seed=20261321 + i,
                             dist_name=name)), flush=True)
    print(json.dumps(run(128, 60, seed=777103, dist_name="gamma2")),
          flush=True)  # alt seed for the discriminating pair
    print(json.dumps(run(512, 40, seed=20261331, dist_name="exp")),
          flush=True)


if __name__ == "__main__":
    main()
