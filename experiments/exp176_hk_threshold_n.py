#!/usr/bin/env python3
"""exp176: HK consensus threshold vs n and initial distribution.
Predictions 1074-1079 recorded before running (Uncertainty175).
Centre check: n agents; consensus rate (a probability over trials) and
mean cluster count reported separately -- near threshold the count
distribution is bimodal (1 vs 2+), so the mean alone misleads.
Alternative mechanism: bridging (denser opinions bridge gaps, consensus
rises with n) vs extremes (larger n draws more extreme opinions,
consensus falls with n). Robustness: Beta(2,2) / Beta(0.5,0.5) initials.
"""
import random, statistics, sys
from bisect import bisect_left, bisect_right
from itertools import accumulate

def hk_sync(x, eps, tol=1e-10, cap=1000):
    x = sorted(x)
    for step in range(1, cap + 1):
        pref = [0.0] + list(accumulate(x))
        new = []
        for v in x:
            lo = bisect_left(x, v - eps)
            hi = bisect_right(x, v + eps)
            new.append((pref[hi] - pref[lo]) / (hi - lo))
        delta = max(abs(a - b) for a, b in zip(new, x))
        x = sorted(new)
        if delta < tol:
            return x, step
    return x, cap

def cluster_count(x, gap=0.01):
    c = 1
    for a, b in zip(x, x[1:]):
        if b - a > gap:
            c += 1
    return c

def run(n, eps, trials, rng, dist="uniform", label=""):
    counts = []
    for _ in range(trials):
        if dist == "uniform":
            x0 = [rng.random() for _ in range(n)]
        elif dist == "beta22":
            x0 = [rng.betavariate(2, 2) for _ in range(n)]
        else:
            x0 = [rng.betavariate(0.5, 0.5) for _ in range(n)]
        x, _ = hk_sync(x0, eps)
        counts.append(cluster_count(x))
    mean = statistics.fmean(counts)
    se = statistics.pstdev(counts) / trials ** 0.5 if trials > 1 else 0.0
    agree = sum(1 for c in counts if c == 1) / trials
    agree_se = (agree * (1 - agree) / trials) ** 0.5
    print(f"{label}{dist} n={n} eps={eps} trials={trials}: agree_rate={agree:.3f} "
          f"SE={agree_se:.3f} clusters mean={mean:.3f} SE={se:.3f} "
          f"median={statistics.median(counts):.1f} max={max(counts)}", flush=True)
    return agree, mean

def main():
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    t = lambda v: max(4, int(v * scale))
    rng = random.Random(176)
    a250, _ = run(250, 0.22, t(200), rng)
    a1000, _ = run(1000, 0.22, t(120), rng)
    a4000, _ = run(4000, 0.22, t(50), rng)
    print(f"agree_diff_250_minus_4000={a250 - a4000:.3f}", flush=True)
    run(1000, 0.24, t(120), rng)
    rng2 = random.Random(1176)
    run(1000, 0.22, t(60), rng2, label="altseed ")
    run(4000, 0.10, t(50), rng)
    run(1000, 0.10, t(80), rng, dist="beta22")
    run(1000, 0.10, t(80), rng, dist="beta0505")

if __name__ == "__main__":
    main()
