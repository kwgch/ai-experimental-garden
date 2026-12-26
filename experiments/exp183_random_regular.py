#!/usr/bin/env python3
"""exp183: random d-regular graph - distances vs short cycles.

Predictions 1120-1126 recorded before running.
Alternatives written in advance:
 - lattice/WS-like: mean distance sqrt(n) scale, clustering O(1) (~0.5).
 - tree/BFS branching (d-1): mean distance ~ log_{d-1} n, ball  d*(d-1)^(r-1).
 - short cycles Poisson with mean (d-1)^k/(2k): triangles O(1) total,
   so clustering ~ 3*E[T]/(n*C(d,2)) -> 0 like 1/n.
Centre check: n positions, nd/2 edges; mean distance / max eccentricity /
triangle count separated (counts are Poisson-scale, mean != typical max).
Robustness: d=5, and n=8000 for the log_{d-1} n shift.
Generation: configuration model pairing + swap repair of self/multi edges.
"""
import math, random, sys
from collections import Counter

def random_regular(n, d, rng):
    assert (n * d) % 2 == 0
    while True:
        stubs = [v for v in range(n) for _ in range(d)]
        rng.shuffle(stubs)
        edges = []
        seen = set()
        bad = []
        for i in range(0, len(stubs), 2):
            a, b = stubs[i], stubs[i + 1]
            if a == b:
                bad.append((a, b)); continue
            e = (a, b) if a < b else (b, a)
            if e in seen:
                bad.append(e); continue
            seen.add(e); edges.append(e)
        # swap-repair bad edges against random good edges
        ok = True
        for (a, b) in bad:
            fixed = False
            for _ in range(2000):
                j = rng.randrange(len(edges))
                c, e2 = edges[j]
                for (x, y, u, w) in ((a, c, b, e2), (a, e2, b, c)):
                    if x == y or u == w:
                        continue
                    e_new1 = (x, y) if x < y else (y, x)
                    e_new2 = (u, w) if u < w else (w, u)
                    if e_new1 == e_new2:
                        continue
                    if e_new1 in seen or e_new2 in seen:
                        continue
                    seen.discard(edges[j]); seen.add(e_new1); seen.add(e_new2)
                    edges[j] = e_new1; edges.append(e_new2)
                    fixed = True; break
                if fixed:
                    break
            if not fixed:
                ok = False; break
        if ok and len(edges) == n * d // 2:
            adj = [0] * n
            nbrs = [[] for _ in range(n)]
            for a, b in edges:
                adj[a] |= 1 << b; adj[b] |= 1 << a
                nbrs[a].append(b); nbrs[b].append(a)
            return edges, adj, nbrs

def bfs_stats(adj, n, sources):
    """Return (mean distance over sources x all nodes, max eccentricity)."""
    total = 0; cnt = 0; max_ecc = 0
    for s in sources:
        visited = 1 << s
        frontier = [s]
        dist = 0
        while frontier:
            nxt_mask = 0
            for v in frontier:
                nxt_mask |= adj[v]
            nxt_mask &= ~visited
            if not nxt_mask:
                break
            dist += 1
            visited |= nxt_mask
            frontier = []
            m = nxt_mask
            while m:
                lsb = m & -m
                frontier.append(lsb.bit_length() - 1)
                m ^= lsb
            total += dist * len(frontier); cnt += len(frontier)
        if dist > max_ecc:
            max_ecc = dist
    return total / cnt, max_ecc

def cycle_stats(edges, adj, nbrs, n, d):
    tri = sum((adj[a] & adj[b]).bit_count() for a, b in edges) // 3
    pair_counts = Counter()
    for v in range(n):
        nb = nbrs[v]
        for i in range(len(nb)):
            for j in range(i + 1, len(nb)):
                a, b = nb[i], nb[j]
                pair_counts[(a, b) if a < b else (b, a)] += 1
    has_c4 = any(c >= 2 for c in pair_counts.values())
    clustering = 3 * tri / (n * d * (d - 1) / 2)
    return tri, has_c4, clustering

def run(n, d, trials, seed, n_sources):
    rng = random.Random(seed)
    mean_dists, max_eccs, tris, c4s, clus = [], [], [], [], []
    for _ in range(trials):
        edges, adj, nbrs = random_regular(n, d, rng)
        sources = rng.sample(range(n), min(n_sources, n))
        md, me = bfs_stats(adj, n, sources)
        tri, has_c4, clustering = cycle_stats(edges, adj, nbrs, n, d)
        mean_dists.append(md); max_eccs.append(me); tris.append(tri)
        c4s.append(1 if has_c4 else 0); clus.append(clustering)
    def mean(xs): return sum(xs) / len(xs)
    def sd(xs):
        m = mean(xs); return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))
    girth_ge5 = sum(1 for t, c in zip(tris, c4s) if t == 0 and c == 0) / trials
    print(f"n={n} d={d} trials={trials} seed={seed} sources={n_sources} "
          f"mean_dist={mean(mean_dists):.4f} sd={sd(mean_dists):.4f} "
          f"SE={sd(mean_dists)/math.sqrt(trials):.4f} "
          f"max_ecc_mean={mean(max_eccs):.3f} max_ecc_max={max(max_eccs)} "
          f"tri_mean={mean(tris):.4f} tri_exist={sum(1 for t in tris if t>0)/trials:.4f} "
          f"c4_exist={mean(c4s):.4f} girth_ge5={girth_ge5:.4f} "
          f"clustering={mean(clus):.6f}", flush=True)
    return mean_dists, max_eccs, tris

def main():
    if "--smoke" in sys.argv:
        run(200, 3, 10, 1, 64); run(200, 5, 5, 2, 64); return
    run(1000, 3, 200, 20261250, 256)
    run(8000, 3, 100, 20261251, 32)
    run(1000, 5, 100, 20261252, 128)   # robustness
    run(1000, 3, 100, 999, 256)        # alt seed

if __name__ == "__main__":
    main()
