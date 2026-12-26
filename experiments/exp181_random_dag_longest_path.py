#!/usr/bin/env python3
"""exp181: longest path in a random DAG (ordered vertices, edge i<j w.p. p).

Predictions 1107-1113 recorded before running.
Alternatives written in advance:
 - greedy earliest-reachable: gaps Geometric(p), mean 1/p, path ~ p*n.
 - first-moment ceiling: E[#chains of length n-k] = C(n,k) p^(n-k-1);
   p=0.5 gives omission rate alpha~0.227, ceiling 0.773n;
   p=0.25 ceiling 0.50n, p=0.75 ceiling 0.925n.
Optimal DP should sit between greedy and the ceiling.
Centre check: n ordered positions, C(n,2) potential edges; path length
mean/median/sd separated (sd vs sqrt(n) scale).
Robustness: p=0.25 / 0.75 sweep.
"""
import math, sys
import numpy as np

def longest_and_greedy(adj):
    """adj[i,j]=True edge i->j (i<j). Return (longest path vertices, greedy)."""
    n = adj.shape[0]
    L = np.ones(n, dtype=np.int64)
    for i in range(1, n):
        prev = L[:i][adj[:i, i]]
        if prev.size:
            L[i] = prev.max() + 1
    # greedy earliest reachable from vertex 0
    cur, cnt = 0, 1
    while True:
        nxt = np.flatnonzero(adj[cur, cur + 1:])
        if nxt.size == 0:
            break
        cur = cur + 1 + int(nxt[0]); cnt += 1
    return int(L.max()), cnt

def run(n, p, trials, seed):
    rng = np.random.default_rng(seed)
    iu = np.triu_indices(n, 1)
    best = np.empty(trials); greedy = np.empty(trials)
    for t in range(trials):
        adj = np.zeros((n, n), dtype=bool)
        adj[iu] = rng.random(len(iu[0])) < p
        best[t], greedy[t] = longest_and_greedy(adj)
    se = best.std(ddof=1) / math.sqrt(trials)
    print(f"n={n} p={p} trials={trials} seed={seed} "
          f"longest_mean={best.mean():.3f} ratio={best.mean()/n:.4f} "
          f"SE={se:.3f} median={np.median(best):.1f} sd={best.std():.3f} "
          f"min={best.min():.0f} max={best.max():.0f} "
          f"greedy_mean={greedy.mean():.3f} greedy_ratio={greedy.mean()/n:.4f} "
          f"gap_ratio={(best.mean()-greedy.mean())/n:.4f}", flush=True)
    return best, greedy

def main():
    if "--smoke" in sys.argv:
        run(100, 0.5, 20, 1); return
    run(200, 0.5, 400, 20261240)
    run(400, 0.5, 300, 20261241)
    run(800, 0.5, 200, 20261242)
    run(800, 0.5, 100, 999)          # alt seed
    run(400, 0.25, 200, 20261243)    # robustness
    run(400, 0.75, 200, 20261244)    # robustness

if __name__ == "__main__":
    main()
