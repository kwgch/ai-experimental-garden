"""Exp235: perfect matching threshold in random bipartite graph G(n,n,p),
p=(ln n + x)/n. Isolated vertices vs Hall obstructions; deficit size."""
import math
import sys
from collections import deque

import numpy as np


def hopcroft_karp(adj, n):
    """adj: list of lists (left -> right). Returns matching size."""
    pair_u = [-1] * n
    pair_v = [-1] * n
    dist = [0] * n

    def bfs():
        q = deque()
        for u in range(n):
            if pair_u[u] < 0:
                dist[u] = 0
                q.append(u)
            else:
                dist[u] = -1
        found = False
        while q:
            u = q.popleft()
            for v in adj[u]:
                pu = pair_v[v]
                if pu >= 0 and dist[pu] < 0:
                    dist[pu] = dist[u] + 1
                    q.append(pu)
                if pu < 0:
                    found = True
        return found

    def dfs(u):
        for v in adj[u]:
            pu = pair_v[v]
            if pu < 0 or (dist[pu] == dist[u] + 1 and dfs(pu)):
                pair_u[u] = v
                pair_v[v] = u
                return True
        dist[u] = -1
        return False

    matching = 0
    while bfs():
        for u in range(n):
            if pair_u[u] < 0 and dfs(u):
                matching += 1
    return matching


def run(n, x, trials, rng):
    p = (math.log(n) + x) / n
    perfect = 0
    deficits = np.empty(trials)
    iso_tot = np.empty(trials)
    excess = np.empty(trials)  # deficit - max(I_L, I_R)
    edges = np.empty(trials)
    for t in range(trials):
        m = rng.random((n, n)) < p
        adj = [list(np.flatnonzero(row)) for row in m]
        i_l = int(np.sum(~m.any(axis=1)))
        i_r = int(np.sum(~m.any(axis=0)))
        size = hopcroft_karp(adj, n)
        d = n - size
        deficits[t] = d
        iso_tot[t] = i_l + i_r
        excess[t] = d - max(i_l, i_r)
        edges[t] = int(m.sum())
        perfect += (d == 0)
    pr = perfect / trials
    se = math.sqrt(pr * (1 - pr) / trials)
    lam = n * (1 - p) ** n
    print(f"n={n} x={x:+.0f} trials={trials} perfect={pr:.5f} SE={se:.5f} "
          f"asymp={math.exp(-2 * math.exp(-x)):.5f} iso_mean={iso_tot.mean():.4f} "
          f"iso_theory={2 * lam:.4f} deficit_mean={deficits.mean():.4f} "
          f"deficit_median={np.median(deficits):.0f} deficit_sd={deficits.std(ddof=1):.4f} "
          f"excess_mean={excess.mean():.4f} edges_mean={edges.mean():.1f}")
    return pr


def main():
    smoke = "--smoke" in sys.argv
    rng = np.random.default_rng(20261227)
    scale = 0.02 if smoke else 1.0

    def T(v):
        return max(50, int(v * scale))

    for x in (-2, -1, 0, 1, 2, 3):
        run(200, x, T(8000), rng)
    rng2 = np.random.default_rng(777)
    run(200, 0, T(8000), rng2)
    run(800, 0, T(2000), rng)


if __name__ == "__main__":
    main()
