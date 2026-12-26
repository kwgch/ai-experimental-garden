#!/usr/bin/env python3
"""exp174 follow-up (Uncertainty174): WS m=20 residual in n -- Poisson
fluctuation of shortcut count, or log n?
Predictions 1060-1065 recorded before running.
Centre check: n positions, nk/2 edges; mean/median distance separated.
Alternative mechanism: Poisson count fluctuation (convexity) creates the
residual -> fixing the count exactly removes the n dependence.
Robustness: k=8, m=80.
"""
import random, statistics, sys
from collections import deque

def ws_exact(n, k, m, rng):
    """Ring lattice with exactly m distinct edges rewired."""
    adj = [set() for _ in range(n)]
    half = k // 2
    edges = [(i, (i + d) % n) for i in range(n) for d in range(1, half + 1)]
    rewired = set(rng.sample(range(len(edges)), m))
    for idx, (i, j) in enumerate(edges):
        if idx in rewired:
            for _ in range(30):
                t = rng.randrange(n)
                if t != i and t not in adj[i]:
                    j = t
                    break
        adj[i].add(j)
        adj[j].add(i)
    return [sorted(s) for s in adj]

def ws_poisson(n, k, m, rng):
    """exp172 style: each edge rewired independently with p=m/edges."""
    adj = [set() for _ in range(n)]
    half = k // 2
    p = m / (n * k // 2)
    for i in range(n):
        for d in range(1, half + 1):
            j = (i + d) % n
            if rng.random() < p:
                for _ in range(20):
                    t = rng.randrange(n)
                    if t != i and t not in adj[i]:
                        j = t
                        break
            adj[i].add(j)
            adj[j].add(i)
    return [sorted(s) for s in adj]

def bfs(adj, src):
    dist = [-1] * len(adj)
    dist[src] = 0
    dq = deque([src])
    while dq:
        u = dq.popleft()
        for v in adj[u]:
            if dist[v] < 0:
                dist[v] = dist[u] + 1
                dq.append(v)
    return dist

def ring_mean(n, k):
    adj = [[(i + d) % n for d in range(-k // 2, k // 2 + 1) if d != 0] for i in range(n)]
    return statistics.fmean(bfs(adj, 0)[1:])

def run(builder, n, k, m, trials, rng, label=""):
    l0 = ring_mean(n, k)
    sources = 12 if n >= 16000 else 24 if n >= 4000 else 40
    ratios, med_ratios = [], []
    for _ in range(trials):
        adj = builder(n, k, m, rng)
        all_d = []
        for s in rng.sample(range(n), min(sources, n)):
            dist = bfs(adj, s)
            all_d.extend(dist[i] for i in range(n) if i != s)
        ratios.append(statistics.fmean(all_d) / l0)
        med_ratios.append(statistics.median(all_d) / l0)
    mean = statistics.fmean(ratios)
    se = statistics.pstdev(ratios) / trials ** 0.5 if trials > 1 else 0.0
    print(f"{label}n={n} k={k} m={m} trials={trials}: L/L0={mean:.4f} SE={se:.4f} "
          f"median_ratio={statistics.fmean(med_ratios):.4f} L0={l0:.3f}", flush=True)
    return mean

def main():
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    t = lambda v: max(2, int(v * scale))
    rng = random.Random(174)
    r = {}
    for n, trials in ((250, 60), (1000, 60), (4000, 60), (16000, 16)):
        r[n] = run(ws_exact, n, 4, 20, t(trials), rng, label="exact ")
    print(f"exact m20 diff n250-n4000 = {r[250] - r[4000]:.4f}", flush=True)
    run(ws_poisson, 4000, 4, 20, t(60), rng, label="poisson ")
    run(ws_exact, 1000, 4, 80, t(60), rng, label="exact ")
    run(ws_exact, 4000, 4, 80, t(40), rng, label="exact ")
    run(ws_exact, 4000, 8, 20, t(40), rng, label="robust ")
    rng2 = random.Random(1174)
    run(ws_exact, 4000, 4, 20, t(30), rng2, label="altseed exact ")

if __name__ == "__main__":
    main()
