#!/usr/bin/env python3
"""exp172 follow-up (Uncertainty171): WS collapse scaling, shortcut count vs p.
Predictions 1045-1051 recorded before running.
Centre check: n positions, nk/2 edges; mean/median distance and sampled
diameter (tail quantity) reported separately.
Alternative mechanism: p fixed governs -> n=4000, p=0.0025 ratio ~0.55.
Robustness: k=8.
"""
import random, statistics, sys
from collections import deque

def ws_graph(n, k, p, rng):
    adj = [set() for _ in range(n)]
    half = k // 2
    for i in range(n):
        for d in range(1, half + 1):
            j = (i + d) % n
            if rng.random() < p:
                # rewire far endpoint to uniform target (no self/duplicate)
                for _ in range(20):
                    t = rng.randrange(n)
                    if t != i and t not in adj[i]:
                        j = t
                        break
            adj[i].add(j)
            adj[j].add(i)
    return [sorted(s) for s in adj]

def bfs(adj, src):
    n = len(adj)
    dist = [-1] * n
    dist[src] = 0
    dq = deque([src])
    while dq:
        u = dq.popleft()
        for v in adj[u]:
            if dist[v] < 0:
                dist[v] = dist[u] + 1
                dq.append(v)
    return dist

def ring_stats(n, k):
    adj = [[(i + d) % n for d in range(-k // 2, k // 2 + 1) if d != 0] for i in range(n)]
    dist = bfs(adj, 0)
    others = dist[1:]
    return statistics.fmean(others), max(dist)

def run(n, k, m, trials, rng, label=""):
    edges = n * k // 2
    p = m / edges
    l0, d0 = ring_stats(n, k)
    ratios, med_ratios, diam_ratios = [], [], []
    sources = 24 if n >= 4000 else 40
    for _ in range(trials):
        adj = ws_graph(n, k, p, rng)
        all_d = []
        diam = 0
        for s in rng.sample(range(n), min(sources, n)):
            dist = bfs(adj, s)
            others = [dist[i] for i in range(n) if i != s]
            all_d.extend(others)
            diam = max(diam, max(dist))
        ratios.append(statistics.fmean(all_d) / l0)
        med_ratios.append(statistics.median(all_d) / l0)
        diam_ratios.append(diam / d0)
    mean = statistics.fmean(ratios)
    se = statistics.pstdev(ratios) / trials ** 0.5
    print(f"{label}n={n} k={k} m={m} p={p:.6f} trials={trials}: L/L0={mean:.4f} SE={se:.4f} "
          f"median_ratio={statistics.fmean(med_ratios):.4f} diam_ratio={statistics.fmean(diam_ratios):.4f} "
          f"L0={l0:.3f}", flush=True)
    return mean

def main():
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    t = lambda x: max(2, int(x * scale))
    rng = random.Random(172)
    for n in (250, 1000, 4000):
        for m in (2, 20):
            run(n, 4, m, t(60), rng)
    run(1000, 8, 20, t(60), rng, label="robust ")
    rng2 = random.Random(1172)
    run(4000, 4, 20, t(30), rng2, label="altseed ")
    run(250, 4, 20, t(30), rng2, label="altseed ")

if __name__ == "__main__":
    main()
