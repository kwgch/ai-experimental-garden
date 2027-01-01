#!/usr/bin/env python3
"""Follow-up sweep for exp723: N scaling and Weibull shape."""
import importlib.util
import json
import pathlib
import numpy as np

_spec = importlib.util.spec_from_file_location(
    "exp723_fiber_bundle",
    pathlib.Path(__file__).with_name("exp723_fiber_bundle.py"))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
simulate = _mod.simulate
constitutive = _mod.constitutive

if __name__ == "__main__":
    rows = []
    for n, reps in [(1000, 4000), (10000, 1000), (100000, 200),
                    (1000000, 40)]:
        r = simulate(n, reps, seed=1000 + n)
        rows.append(r)
        print(json.dumps(r), flush=True)
    ns = np.array([r["n"] for r in rows], dtype=float)
    slope_max = float(np.polyfit(np.log(ns),
                                 np.log([r["max_pre_mean"] for r in rows]),
                                 1)[0])
    slope_sd = float(np.polyfit(np.log(ns),
                                np.log([r["fc_sd"] for r in rows]), 1)[0])
    print(json.dumps({
        "slope_max_pre": slope_max, "slope_fc_sd": slope_sd,
        "sd_ratio_1e3_1e6": rows[0]["fc_sd"] / rows[-1]["fc_sd"],
        "fc_bias_1e3": rows[0]["fc_mean"] - 0.25,
        "bursts_per_n_ratio_1e6_1e4": (rows[-1]["bursts_per_n"]
                                        / rows[1]["bursts_per_n"]),
        "burst_mean_ratio_1e6_1e3": (rows[-1]["burst_mean"]
                                      / rows[0]["burst_mean"]),
    }))
    for m in (1.0, 5.0):
        print(json.dumps({"theory_weibull": constitutive("weibull", m)},
                         default=float))
        print(json.dumps(simulate(200000, 200, seed=730 + int(m),
                                  dist="weibull", m=m)))
