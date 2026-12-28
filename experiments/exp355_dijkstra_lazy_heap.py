#!/usr/bin/env python3
"""exp355: Dijkstra lazy-heap pushes = improvements, not edges?

Directed random graph n=4000 out-degree 4, reps=20, weights const/uniform/
exp/lognormal(sigma2)/pareto(alpha1.5). Robustness: 63x63 grid uniform.
Counts pushes, stale pops, relax attempts, reachable, distance median/mean.
Scale via env EXP355_SCALE (smoke).
"""
import heapq
import math
import os
import random
import statistics

SCALE = float(os.environ.get("EXP355_SCALE", "1"))


def dijkstra(adj, n, src=0):
    dist = [math.inf] * n
    dist[src] = 0.0
    heap = [(0.0, src)]
    pushes = 1
    stale = 0
    relax = 0
    settled = 0
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist[u]:
            stale += 1
            continue
        settled += 1
        for v, w in adj[u]:
            relax += 1
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                heapq.heappush(heap, (nd, v))
                pushes += 1
    return dist, pushes, stale, relax, settled


def make_random(n, deg, rng, weight):
    adj = []
    for u in range(n):
        targets = set()
        while len(targets) < deg:
            v = rng.randrange(n)
            if v != u:
                targets.add(v)
        adj.append([(v, weight(rng)) for v in sorted(targets)])
    return adj


def make_grid(side, rng):
    n = side * side
    adj = [[] for _ in range(n)]
    for r in range(side):
        for c in range(side):
            u = r * side + c
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                rr, cc = r + dr, c + dc
                if 0 <= rr < side and 0 <= cc < side:
                    adj[u].append((rr * side + cc, rng.random()))
    return adj


WEIGHTS = {
    "const": lambda rng: 1.0,
    "uniform": lambda rng: rng.random(),
    "exp": lambda rng: rng.expovariate(1.0),
    "lognormal2": lambda rng: math.exp(rng.gauss(0.0, 2.0)),
    "pareto1.5": lambda rng: rng.paretovariate(1.5),
}


def run_case(name, adj, n):
    dist, pushes, stale, relax, settled = dijkstra(adj, n)
    reach = [d for d in dist if d < math.inf]
    return {
        "name": name, "reach_frac": len(reach) / n,
        "push_per_reach": pushes / len(reach),
        "stale_per_push": stale / pushes,
        "relax_per_reach": relax / len(reach),
        "dist_median": statistics.median(reach),
        "dist_mean": statistics.fmean(reach),
        "dist_max": max(reach),
    }


def main():
    n = max(200, int(4000 * SCALE))
    reps = max(2, int(20 * SCALE)) if SCALE < 1 else 20
    print(f"n={n} deg=4 reps={reps} scale={SCALE}")
    for name, weight in WEIGHTS.items():
        rows = []
        for rep in range(reps):
            # topology and weights on separate streams: paired across weights
            rng = random.Random(355000 + rep)
            wrng = random.Random(355900 + rep)
            adj = make_random(n, 4, rng, lambda r, w=weight, wr=wrng: w(wr))
            rows.append(run_case(name, adj, n))
        for key in ("reach_frac", "push_per_reach", "stale_per_push",
                    "relax_per_reach", "dist_median", "dist_mean", "dist_max"):
            vals = [r[key] for r in rows]
            sd = statistics.pstdev(vals) if len(vals) > 1 else 0.0
            print(f"{name} {key} mean={statistics.fmean(vals):.4f} "
                  f"median={statistics.median(vals):.4f} seed_sd={sd:.4f} "
                  f"min={min(vals):.4f} max={max(vals):.4f}")
    side = max(10, int(63 * math.sqrt(SCALE)))
    rows = []
    for rep in range(reps):
        rng = random.Random(355500 + rep)
        adj = make_grid(side, rng)
        rows.append(run_case("grid", adj, side * side))
    print(f"grid side={side} n={side*side} reps={reps}")
    for key in ("reach_frac", "push_per_reach", "stale_per_push",
                "relax_per_reach", "dist_median", "dist_mean", "dist_max"):
        vals = [r[key] for r in rows]
        sd = statistics.pstdev(vals) if len(vals) > 1 else 0.0
        print(f"grid {key} mean={statistics.fmean(vals):.4f} "
              f"median={statistics.median(vals):.4f} seed_sd={sd:.4f} "
              f"min={min(vals):.4f} max={max(vals):.4f}")


if __name__ == "__main__":
    main()
