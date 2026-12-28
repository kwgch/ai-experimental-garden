#!/usr/bin/env python3
"""exp393: Dial bucket Dijkstra vs binary heap -- where is the crossover in C?

Directed random graph n=20000 out-degree 4, integer weights.
Dial (circular bucket, width C+1) scans every integer distance from 0 to
Dmax, so its extra cost over the shared relaxations is pushes + (Dmax+1)
bucket scans. The binary heap's extra cost is key comparisons
(sift-up + sift-down, counted exactly with a custom heap).
Naive bound O(C*n) suggests Dial dies at modest C; the alternative is
that Dmax is only a few C (small-edge selection on a random graph), so
the crossover sits near C ~ n * heap_comp / (Dmax/C), i.e. ~1e5.
Alternative mechanism: bimodal weights (mostly 1, rarely C) -- Dmax is
then set by the small-edge subgraph, not by C. Robustness: shifted
weights (no small edges) and a grid (hop diameter large).
Centre check: n, reps explicit; distance mean/median/max separated
(bimodal mean is tail-dominated).
"""
import math
import os
import random
from statistics import mean, median, pstdev

SCALE = float(os.environ.get("SCALE", "1"))


class CountingHeap:
    def __init__(self):
        self.a = []
        self.comp = 0

    def push(self, x):
        a = self.a
        a.append(x)
        i = len(a) - 1
        while i > 0:
            p = (i - 1) // 2
            self.comp += 1
            if a[p][0] <= a[i][0]:
                break
            a[p], a[i] = a[i], a[p]
            i = p

    def pop(self):
        a = self.a
        top = a[0]
        last = a.pop()
        if a:
            a[0] = last
            i = 0
            while True:
                l, r, m = 2 * i + 1, 2 * i + 2, i
                if l < len(a):
                    self.comp += 1
                    if a[l][0] < a[m][0]:
                        m = l
                if r < len(a):
                    self.comp += 1
                    if a[r][0] < a[m][0]:
                        m = r
                if m == i:
                    break
                a[i], a[m] = a[m], a[i]
                i = m
        return top


def heap_dijkstra(adj, n):
    dist = [math.inf] * n
    dist[0] = 0
    h = CountingHeap()
    h.push((0, 0))
    pushes = 1
    relax = 0
    while h.a:
        d, u = h.pop()
        if d > dist[u]:
            continue
        for v, w in adj[u]:
            relax += 1
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                h.push((nd, v))
                pushes += 1
    return dist, pushes, relax, h.comp


def dial_dijkstra(adj, n, cmax):
    """Circular bucket of width cmax+1; scans count every integer step."""
    dist = [math.inf] * n
    dist[0] = 0
    width = cmax + 1
    buckets = [[] for _ in range(width)] if width <= 200000 else None
    pending = {0: [0]} if buckets is None else None
    if buckets is not None:
        buckets[0].append(0)
    pushes = 1
    relax = 0
    cur = 0
    scans = 0
    remaining = 1  # pending entries (incl. stale)
    while remaining > 0:
        if buckets is not None:
            bucket = buckets[cur % width]
            buckets[cur % width] = []
        else:
            bucket = pending.pop(cur, [])
        scans += 1
        for u in bucket:
            remaining -= 1
            if dist[u] != cur:
                continue  # stale entry
            for v, w in adj[u]:
                relax += 1
                nd = cur + w
                if nd < dist[v]:
                    dist[v] = nd
                    if buckets is not None:
                        buckets[nd % width].append(v)
                    else:
                        pending.setdefault(nd, []).append(v)
                    pushes += 1
                    remaining += 1
        cur += 1
    return dist, pushes, relax, scans


def make_random(n, deg, rng, weight):
    adj = []
    for u in range(n):
        tg = set()
        while len(tg) < deg:
            v = rng.randrange(n)
            if v != u:
                tg.add(v)
        adj.append([(v, weight(rng)) for v in sorted(tg)])
    return adj


def make_grid(side, rng, cmax):
    n = side * side
    adj = [[] for _ in range(n)]
    for r in range(side):
        for c in range(side):
            u = r * side + c
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                rr, cc = r + dr, c + dc
                if 0 <= rr < side and 0 <= cc < side:
                    adj[u].append((rr * side + cc, rng.randint(1, cmax)))
    return adj


def run_case(name, adj, n, cmax):
    dist_h, pushes, relax, comp = heap_dijkstra(adj, n)
    dist_d, pushes_d, relax_d, scans = dial_dijkstra(adj, n, cmax)
    # distances/relaxations identical; push counts may differ by tie order
    # among equal-distance nodes (heap: node id, Dial: insertion order)
    assert dist_h == dist_d and relax == relax_d
    reach = [d for d in dist_h if d < math.inf]
    nr = len(reach)
    heap_total = (relax + comp) / nr
    dial_total = (relax + pushes_d + scans) / nr
    return {
        "reach_frac": nr / n,
        "push_per_reach": pushes / nr,
        "heapcomp_per_reach": comp / nr,
        "scans_per_reach": scans / nr,
        "dmed": median(reach),
        "dmean": mean(reach),
        "dmax": max(reach),
        "dmed_over_C": median(reach) / cmax,
        "dmax_over_C": max(reach) / cmax,
        "heap_total": heap_total,
        "dial_total": dial_total,
        "dial_push_per_reach": pushes_d / nr,
        "ratio": dial_total / heap_total,
    }


CONDITIONS = [
    # name, kind, C, reps(full scale)
    ("uniform_C1000", "uniform", 1000, 5),
    ("uniform_C100000", "uniform", 100000, 5),
    ("uniform_C300000", "uniform", 300000, 5),
    ("bimodal_p90_C100000", "bimodal", 100000, 5),
    ("shifted_C1000", "shifted", 1000, 5),
    ("grid_C100", "grid", 100, 3),
    ("grid_C10000", "grid", 10000, 3),
]


def main():
    n = 20000 if SCALE >= 0.5 else 2000
    side = 141 if SCALE >= 0.5 else 45
    for name, kind, cmax, reps in CONDITIONS:
        reps = reps if SCALE >= 0.5 else 2
        rows = []
        for rep in range(reps):
            rng = random.Random(393000 + rep)
            if kind == "grid":
                adj = make_grid(side, rng, cmax)
                rows.append(run_case(name, adj, side * side, cmax))
            else:
                if kind == "uniform":
                    weight = lambda r, C=cmax: r.randint(1, C)
                elif kind == "bimodal":
                    weight = lambda r, C=cmax: 1 if r.random() < 0.9 else C
                else:  # shifted: C-9..C
                    weight = lambda r, C=cmax: C - r.randint(0, 9)
                adj = make_random(n, 4, rng, weight)
                rows.append(run_case(name, adj, n, cmax))
        for key in rows[0]:
            vals = [r[key] for r in rows]
            print(f"{name} reps={reps} {key}={mean(vals):.4f}"
                  f"(rep_sd{pstdev(vals):.4f},median{median(vals):.4f})",
                  flush=True)


if __name__ == "__main__":
    main()
