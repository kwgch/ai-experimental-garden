"""Banach matchbox scaling: exact stats vs n, and bias crossover p=0.5+c/sqrt(n)."""
import math
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp685_banach_matchbox import exact_stats, simulate


def scaling_table(ns=(25, 100, 400, 1600)):
    rows = []
    for n in ns:
        ex = exact_stats(n)
        rows.append({"n": n, "mean_sqrt": ex["mean"] / math.sqrt(n),
                     "median_sqrt": ex["median"] / math.sqrt(n),
                     "p0_sqrt": ex["p0"] * math.sqrt(n),
                     "tail_2sqrt": ex["tail_2sqrt"], "sd_sqrt": ex["sd"] / math.sqrt(n)})
    return rows


if __name__ == "__main__":
    for r in scaling_table():
        print({k: round(v, 6) if isinstance(v, float) else v for k, v in r.items()})
    print("limits mean", 2 / math.sqrt(math.pi), "median", 0.9538725524,
          "p0", 1 / math.sqrt(math.pi), "tail", math.erfc(1))
    for p in (0.5, 0.55, 0.60):
        s = simulate(n=400, reps=50000, seed=700 + int(p * 100), p=p)
        print(f"n=400 p={p}: mean={s['mean']:.3f} mean/sqrt(n)={s['mean']/20:.4f} "
              f"median={s['median']} se={s['se']:.3f}")
