#!/usr/bin/env python3
"""exp184 (follow-up, Uncertainty183): DAG longest-path fluctuation scaling.

Predictions 1127-1132 recorded before running.
exp181: ratio 0.580 at p=0.5, sd=10.81 at n=800. Is sd ~ sqrt(n)
(coefficient 0.382), n^(1/3) (KPZ-like), or constant?
Alternatives written in advance: sd ratio sd(1600)/sd(200) = 2.83 (sqrt),
2.0 (cube root), 1.0 (constant).
Centre check: n ordered positions, C(n,2) potential edges; mean/median/
sd/skewness separated.
Robustness: p=0.25 at n=800.
"""
import math, sys
import numpy as np

def longest(adj):
    n = adj.shape[0]
    L = np.ones(n, dtype=np.int64)
    for i in range(1, n):
        prev = L[:i][adj[:i, i]]
        if prev.size:
            L[i] = prev.max() + 1
    return int(L.max())

def run(n, p, trials, seed):
    rng = np.random.default_rng(seed)
    iu = np.triu_indices(n, 1)
    best = np.empty(trials)
    for t in range(trials):
        adj = np.zeros((n, n), dtype=bool)
        adj[iu] = rng.random(len(iu[0])) < p
        best[t] = longest(adj)
    m = best.mean(); sd = best.std(ddof=1)
    skew = float(((best - m) ** 3).mean() / best.std() ** 3)
    print(f"n={n} p={p} trials={trials} seed={seed} "
          f"mean={m:.3f} ratio={m/n:.4f} SE={sd/math.sqrt(trials):.3f} "
          f"median={np.median(best):.1f} median_minus_mean={np.median(best)-m:.3f} "
          f"sd={sd:.3f} sd_over_sqrt_n={sd/math.sqrt(n):.4f} skew={skew:.3f} "
          f"min={best.min():.0f} max={best.max():.0f}", flush=True)
    return best

def main():
    if "--smoke" in sys.argv:
        run(100, 0.5, 20, 1); return
    run(200, 0.5, 300, 20261260)
    run(400, 0.5, 300, 20261261)
    run(800, 0.5, 300, 20261262)
    run(1600, 0.5, 200, 20261263)
    run(800, 0.5, 200, 999)          # alt seed
    run(800, 0.25, 200, 20261264)    # robustness

if __name__ == "__main__":
    main()
