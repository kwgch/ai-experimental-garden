#!/usr/bin/env python3
"""exp509 transfer GxJ: uniform spanning tree on grids.

Motif J (boundary/small component decides, exp467/470 boundary ring)
and motif G (extremes dominate, exp493 MST max degree) transferred to
the uniform spanning tree (UST, Wilson's algorithm) on 2D grids.
Alternative mechanism: iid-weight MST on the same grid.
Robustness: torus (no boundary).
"""
import random
import statistics
from collections import deque


def grid_adj(L, torus=False):
    adj = []
    for y in range(L):
        for x in range(L):
            nb = []
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = x + dx, y + dy
                if torus:
                    nb.append((ny % L) * L + (nx % L))
                elif 0 <= nx < L and 0 <= ny < L:
                    nb.append(ny * L + nx)
            adj.append(nb)
    return adj


def wilson(adj, rng):
    """Uniform spanning tree via Wilson's loop-erased random walks.
    Returns edge list [(u, v), ...] with len == n-1."""
    n = len(adj)
    in_tree = [False] * n
    in_tree[0] = True
    nxt = [-1] * n
    edges = []
    for start in range(n):
        if in_tree[start]:
            continue
        u = start
        while not in_tree[u]:
            v = rng.choice(adj[u])
            nxt[u] = v
            u = v
        u = start
        while not in_tree[u]:
            in_tree[u] = True
            edges.append((u, nxt[u]))
            u = nxt[u]
    return edges


def mst_grid(L, rng):
    edges = []
    for y in range(L):
        for x in range(L):
            u = y * L + x
            if x + 1 < L:
                edges.append((rng.random(), u, u + 1))
            if y + 1 < L:
                edges.append((rng.random(), u, u + L))
    edges.sort()
    parent = list(range(L * L))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    out = []
    for _, u, v in edges:
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv
            out.append((u, v))
    return out


def degrees(n, edges):
    deg = [0] * n
    for u, v in edges:
        deg[u] += 1
        deg[v] += 1
    return deg


def diameter(n, edges):
    adj = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)

    def farthest(s):
        dist = [-1] * n
        dist[s] = 0
        dq = deque([s])
        far = s
        while dq:
            u = dq.popleft()
            far = u
            for w in adj[u]:
                if dist[w] < 0:
                    dist[w] = dist[u] + 1
                    dq.append(w)
        return far, dist[far]

    a, _ = farthest(0)
    _, d = farthest(a)
    return d


def summarize(vals):
    m = statistics.mean(vals)
    se = statistics.stdev(vals) / len(vals) ** 0.5 if len(vals) > 1 else 0.0
    return m, se


def run_grid(L, trials, seed, torus=False):
    rng = random.Random(seed)
    adj = grid_adj(L, torus)
    n = L * L
    corners = [0, L - 1, L * (L - 1), n - 1]
    edge_nodes = [i for i in range(n)
                  if (i % L in (0, L - 1) or i // L in (0, L - 1))
                  and i not in corners]
    interior = [i for i in range(n) if i not in corners and i not in edge_nodes]
    leaf_all, leaf_corner, leaf_edge, leaf_int = [], [], [], []
    deg4_frac, maxdeg, diams, deg2_int = [], [], [], []
    for _ in range(trials):
        edges = wilson(adj, rng)
        deg = degrees(n, edges)
        leaf_all.append(sum(d == 1 for d in deg) / n)
        leaf_corner.append(sum(deg[i] == 1 for i in corners) / len(corners))
        leaf_edge.append(sum(deg[i] == 1 for i in edge_nodes) / len(edge_nodes))
        leaf_int.append(sum(deg[i] == 1 for i in interior) / len(interior))
        deg2_int.append(sum(deg[i] == 2 for i in interior) / len(interior))
        deg4_frac.append(sum(d == 4 for d in deg) / n)
        maxdeg.append(max(deg))
        diams.append(diameter(n, edges))
    out = {}
    for name, vals in [("leaf_all", leaf_all), ("leaf_corner", leaf_corner),
                       ("leaf_edge", leaf_edge), ("leaf_int", leaf_int),
                       ("deg2_int", deg2_int), ("deg4_frac", deg4_frac),
                       ("diameter", diams)]:
        out[name] = summarize(vals)
    out["p_max4"] = sum(d == 4 for d in maxdeg) / trials
    out["diam_median"] = statistics.median(diams)
    return out


def main():
    for L, trials, seed in [(16, 300, 50901), (24, 150, 50902)]:
        r = run_grid(L, trials, seed)
        print(f"grid L={L} trials={trials}")
        for k, v in r.items():
            print(f"  {k}: {v}")
    r = run_grid(16, 300, 50903, torus=True)
    print("torus L=16 trials=300")
    for k, v in r.items():
        print(f"  {k}: {v}")
    # alternative mechanism: MST on same grid
    rng = random.Random(50904)
    leaf = []
    for _ in range(300):
        deg = degrees(256, mst_grid(16, rng))
        leaf.append(sum(d == 1 for d in deg) / 256)
    print(f"mst grid L=16 leaf_all: {summarize(leaf)}")


if __name__ == "__main__":
    main()
