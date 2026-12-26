#!/usr/bin/env python3
"""exp169: Watts-Strogatz rewiring - distance collapse vs clustering.
Predictions 1025-1031 recorded before running.
Centre check: n=1000 positions, n*k/2 edges; mean/median distance and
diameter (max, a tail quantity) reported separately; clustering is a
local triangle density, not a distance summary.
"""
import random, statistics, sys
from collections import deque

def build(n, half_k, p, rng):
    adj = [set() for _ in range(n)]
    for i in range(n):
        for d in range(1, half_k + 1):
            j = (i + d) % n
            if rng.random() < p:
                # rewire: random target, no self-loop / duplicate of i's edges
                for _ in range(20):
                    cand = rng.randrange(n)
                    if cand != i and cand not in adj[i]:
                        j = cand
                        break
            adj[i].add(j); adj[j].add(i)
    return adj

def stats(adj):
    n = len(adj)
    total = 0; pairs = 0; diameter = 0; dists_sample = []
    for s in range(n):
        dist = [-1] * n; dist[s] = 0; q = deque([s])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if dist[v] < 0:
                    dist[v] = dist[u] + 1; q.append(v)
        assert min(dist) >= 0, "disconnected"
        diameter = max(diameter, max(dist))
        total += sum(dist); pairs += n - 1
        if s % 50 == 0:
            dists_sample.extend(d for d in dist if d > 0)
    # clustering: mean local coefficient
    cl = []
    for i in range(n):
        nb = list(adj[i]); deg = len(nb)
        if deg < 2:
            cl.append(0.0); continue
        links = sum(1 for a in range(deg) for b in range(a + 1, deg) if nb[b] in adj[nb[a]])
        cl.append(2 * links / (deg * (deg - 1)))
    return diameter, total / pairs, statistics.median(dists_sample), statistics.fmean(cl)

def run(n, half_k, p, trials, rng, label=""):
    D, M, Md, C = [], [], [], []
    for _ in range(trials):
        d, m, md, c = stats(build(n, half_k, p, rng))
        D.append(d); M.append(m); Md.append(md); C.append(c)
    def ms(xs):
        return statistics.fmean(xs), (statistics.pstdev(xs) / trials ** 0.5 if trials > 1 else 0.0)
    dm, dse = ms(D); mm, mse = ms(M); cm, cse = ms(C)
    print(f"{label}n={n} k={2*half_k} p={p} trials={trials}: diameter={dm:.2f} SE={dse:.2f} "
          f"mean_dist={mm:.3f} SE={mse:.3f} median_dist={statistics.fmean(Md):.2f} "
          f"clustering={cm:.4f} SE={cse:.4f}", flush=True)
    return mm

def main():
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    t = lambda x: max(2, int(x * scale))
    rng = random.Random(169)
    run(1000, 2, 0.0, t(3), rng)
    run(1000, 2, 0.001, t(200), rng)
    m4 = run(1000, 2, 0.01, t(200), rng)
    run(1000, 2, 0.1, t(100), rng)
    run(1000, 2, 1.0, t(100), rng)
    rng2 = random.Random(1169)
    run(1000, 2, 0.01, t(80), rng2, label="altseed ")
    m6 = run(1000, 3, 0.01, t(100), rng, label="robust ")
    print(f"k6/k4 mean_dist ratio p=0.01: {m6/m4:.3f}")

if __name__ == "__main__":
    main()
