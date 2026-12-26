#!/usr/bin/env python3
"""exp173: Hegselmann-Krause bounded confidence: consensus vs clusters.
Predictions 1052-1059 recorded before running.
Centre check: n=1000 agents; cluster count mean/median, largest share and
final sd reported separately (mean cluster count mixes consensus/split).
Alternative mechanisms: equal-spacing clusters 1/(2eps) (5 at eps=0.1),
or unrestricted averaging (always 1 cluster).
Robustness: asynchronous random-order update at eps=0.1; eps=1 control.
"""
import random, statistics, sys
from bisect import bisect_left, bisect_right
from itertools import accumulate

def hk_sync(x, eps, tol=1e-10, cap=1000):
    x = sorted(x)
    n = len(x)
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

def hk_async(x, eps, rng, tol=1e-8, cap=300):
    x = list(x)
    n = len(x)
    order = list(range(n))
    for sweep in range(1, cap + 1):
        rng.shuffle(order)
        delta = 0.0
        for i in order:
            v = x[i]
            s = 0.0
            c = 0
            for w in x:
                if -eps <= w - v <= eps:
                    s += w
                    c += 1
            nv = s / c
            delta = max(delta, abs(nv - v))
            x[i] = nv
        if delta < tol:
            return sorted(x), sweep
    return sorted(x), cap

def cluster_stats(x, gap=0.01):
    sizes = [1]
    for a, b in zip(x, x[1:]):
        if b - a > gap:
            sizes.append(1)
        else:
            sizes[-1] += 1
    return len(sizes), max(sizes) / len(x)

def run_sync(eps, trials, rng, label=""):
    counts, shares, sds, steps = [], [], [], []
    for _ in range(trials):
        x0 = [rng.random() for _ in range(1000)]
        x, st = hk_sync(x0, eps)
        c, share = cluster_stats(x)
        counts.append(c)
        shares.append(share)
        sds.append(statistics.pstdev(x))
        steps.append(st)
    mean = statistics.fmean(counts)
    se = statistics.pstdev(counts) / trials ** 0.5 if trials > 1 else 0.0
    agree = sum(1 for c in counts if c == 1) / trials
    print(f"{label}eps={eps} trials={trials}: clusters mean={mean:.3f} SE={se:.3f} "
          f"median={statistics.median(counts):.1f} agree_rate={agree:.3f} "
          f"max_share={statistics.fmean(shares):.3f} final_sd={statistics.fmean(sds):.4f} "
          f"steps_median={statistics.median(steps):.0f} steps_max={max(steps)}", flush=True)
    return mean

def main():
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    t = lambda v: max(2, int(v * scale))
    rng = random.Random(173)
    means = {}
    for eps in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30):
        means[eps] = run_sync(eps, t(60), rng)
    print(f"ratio clusters eps0.05/eps0.10 = {means[0.05] / means[0.10]:.3f}", flush=True)
    rng2 = random.Random(1173)
    run_sync(0.10, t(30), rng2, label="altseed ")
    run_sync(0.20, t(30), rng2, label="altseed ")
    # robustness: asynchronous, smaller n for speed (cluster count is the metric)
    counts = []
    trials = t(24)
    for _ in range(trials):
        x0 = [rng.random() for _ in range(500)]
        x, sweeps = hk_async(x0, 0.10, rng)
        c, share = cluster_stats(x)
        counts.append(c)
    print(f"robust async eps=0.10 n=500 trials={trials}: clusters mean={statistics.fmean(counts):.3f} "
          f"median={statistics.median(counts):.1f}", flush=True)
    # control eps=1: one-step consensus at the mean
    x0 = [rng.random() for _ in range(1000)]
    x, st = hk_sync(x0, 1.0)
    c, share = cluster_stats(x)
    print(f"control eps=1.0: clusters={c} steps={st} mean={statistics.fmean(x):.4f} "
          f"initial_mean={statistics.fmean(x0):.4f}", flush=True)

if __name__ == "__main__":
    main()
