#!/usr/bin/env python3
"""exp638 follow-up: hysteresis, subsidy cliff, loading sweep.

Reuses exp637 pool iteration. Bimodal risk: full-enrollment and
high-risk-only equilibria can coexist (hysteresis). Uniform:
subsidy rescue cliff at s* = lam - r; loading cliff at lam = r.
"""
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp637_insurance_pool import iterate_pool, sample_ps


def cond(dist, r, start="full", lam=0.1, subsidy=0.0, n=20000,
         reps=40, seed0=6380):
    shares = []
    for rep in range(reps):
        rng = random.Random(seed0 + rep)
        ps = sample_ps(rng, n, dist)
        res = iterate_pool(ps, r, lam=lam, subsidy=subsidy, start=start)
        shares.append(res["share"])
    return {"dist": dist, "r": r, "start": start, "lam": lam,
            "subsidy": subsidy, "share_mean": statistics.fmean(shares),
            "share_median": statistics.median(shares),
            "share_sd": statistics.pstdev(shares)}


def main():
    for r in [0.3, 0.6, 0.7, 0.85]:
        print("bimodal full", cond("bimodal", r, "full"), flush=True)
        print("bimodal high", cond("bimodal", r, "high"), flush=True)
    for s in [0.04, 0.06, 0.15]:
        print("uniform subsidy", cond("uniform", 0.05, subsidy=s),
              flush=True)
    for lam in [0.0, 0.19, 0.3]:
        print("uniform loading", cond("uniform", 0.2, lam=lam),
              flush=True)


if __name__ == "__main__":
    main()
