"""Follow-up exp683: d sweep, n sweep, skewed candidate distribution."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp683_power_of_two_choices import run_choices, simulate  # noqa: E402


def simulate_skewed(n=10000, d=2, reps=200, seed=684, hot_frac=0.1, hot_p=0.5):
    """Each candidate: with prob hot_p uniform over top hot_frac bins, else uniform all."""
    rng = np.random.default_rng(seed)
    hot_n = int(n * hot_frac)
    maxs = []
    for _ in range(reps):
        is_hot = rng.random((n, d)) < hot_p
        cand = np.where(is_hot, rng.integers(0, hot_n, size=(n, d)),
                        rng.integers(0, n, size=(n, d)))
        if d == 1:
            loads = np.bincount(cand[:, 0], minlength=n)
        else:
            loads = np.array(run_choices(cand.tolist(), n))
        maxs.append(loads.max())
    maxs = np.array(maxs, dtype=float)
    return {"max_mean": float(maxs.mean()),
            "max_se": float(maxs.std() / np.sqrt(reps)),
            "max_median": float(np.median(maxs))}


if __name__ == "__main__":
    base = {}
    for d in (1, 2, 3, 4, 6, 8, 16):
        r = simulate(d=d, reps=200, seed=700 + d)
        base[d] = r["max_mean"]
        print(f"d_sweep d={d}", r)
    print("benefit_frac_d2_of_d16",
          (base[1] - base[2]) / (base[1] - base[16]))
    for n, reps in ((100, 2000), (1000, 500), (10000, 200), (100000, 50)):
        r1 = simulate(n=n, d=1, reps=reps, seed=720)
        r2 = simulate(n=n, d=2, reps=reps, seed=721)
        print(f"n_sweep n={n} d1={r1['max_mean']:.3f} d2={r2['max_mean']:.3f} "
              f"gap={r1['max_mean'] - r2['max_mean']:.3f} "
              f"frac5_d1={r1['frac_ge5']:.5f} frac5_d2={r2['frac_ge5']:.5f}")
    for d in (1, 2):
        print(f"skewed d={d}", simulate_skewed(d=d, seed=730 + d))
