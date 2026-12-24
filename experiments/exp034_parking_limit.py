#!/usr/bin/env python3
"""Experiment 034 (follow-up to 032 / Uncertainty 39): Renyi parking
coverage as w -> 1 (minimum car length lo = 1-w -> 0). Linear
extrapolation of exp032 caps coverage near 0.947; the uncovered
fraction instead looked proportional to sqrt(lo), which sends
coverage to 1. Reuses exp032's event-driven simulator.
"""
import importlib.util
import math
import os
import random
import statistics

_spec = importlib.util.spec_from_file_location(
    "exp032", os.path.join(os.path.dirname(__file__),
                           "exp032_parking_width.py"))
_e32 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_e32)
simulate = _e32.simulate


def run(seed=42):
    rng = random.Random(seed)
    res = {}
    plan = [(1000, 0.95, 80), (1000, 0.99, 40), (200, 0.99, 80),
            (200, 0.999, 40)]
    for L, w, trials in plan:
        cov, lens, cars = [], [], []
        for _ in range(trials):
            r = simulate(L, w, rng)
            cov.append(r["coverage"])
            lens.append(r["mean_length"])
            cars.append(r["cars"])
        tag = f"L{L}_w{w}"
        res[f"{tag}_coverage"] = statistics.mean(cov)
        res[f"{tag}_coverage_se"] = statistics.pstdev(cov) / math.sqrt(trials)
        res[f"{tag}_mean_length"] = statistics.mean(lens)
        res[f"{tag}_cars"] = statistics.mean(cars)
    res["w0.99_L200_minus_L1000"] = (res["L200_w0.99_coverage"]
                                     - res["L1000_w0.99_coverage"])
    return res


def main():
    for seed in (42, 1234):
        print(f"seed={seed}")
        r = run(seed=seed)
        for k, v in r.items():
            print(f"  {k}: {v:.5f}")


if __name__ == "__main__":
    main()
