"""exp231: uniform Cayley tree via Pruefer sequences.

Degree of a vertex is 1 + (count in Pruefer sequence), so degree-1 is
Bin(n-2, 1/n) -> Poisson(1): leaves and degree-2 vertices both have
fraction e^-1, max degree is ~8 at n=20000.  Distances, however, live
on the sqrt(n) (continuum random tree) scale, unlike the random
recursive tree (exp121: leaves 1/2, height e log n).
Alternative mechanism: recursive-tree-like log n distances.
Robustness: n=2000 degree statistics.
Centre check: vertex count n, Pruefer length n-2; fractions are bounded
means with trial SE, max degree / diameter / height reported as
mean+median (discrete, skewed).
"""
import heapq
import sys

import numpy as np


def prufer_edges(seq, n):
    """Decode a Pruefer sequence (labels 0..n-1) into an edge list."""
    deg = [1] * n
    for x in seq:
        deg[x] += 1
    leaves = [i for i in range(n) if deg[i] == 1]
    heapq.heapify(leaves)
    edges = []
    for x in seq:
        leaf = heapq.heappop(leaves)
        edges.append((leaf, int(x)))
        deg[leaf] -= 1
        deg[x] -= 1
        if deg[x] == 1:
            heapq.heappush(leaves, int(x))
    a = heapq.heappop(leaves)
    b = heapq.heappop(leaves)
    edges.append((a, b))
    return edges


def degrees_from_prufer(seq, n):
    counts = np.bincount(np.asarray(seq, dtype=np.int64), minlength=n)
    return counts + 1


def tree_stats(edges, n, root=0):
    """Return (height from root, diameter, mean pair distance)."""
    adj = [[] for _ in range(n)]
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)

    def bfs(src):
        dist = [-1] * n
        dist[src] = 0
        order = [src]
        for u in order:
            for w in adj[u]:
                if dist[w] < 0:
                    dist[w] = dist[u] + 1
                    order.append(w)
        return dist, order

    dist_root, order = bfs(root)
    height = max(dist_root)
    far = max(range(n), key=lambda i: dist_root[i])
    dist_far, _ = bfs(far)
    diameter = max(dist_far)
    # mean pair distance via edge contributions sz*(n-sz)
    parent = [-1] * n
    parent[root] = root
    stack = [root]
    bfs_order = []
    while stack:
        u = stack.pop()
        bfs_order.append(u)
        for w in adj[u]:
            if parent[w] < 0:
                parent[w] = u
                stack.append(w)
    size = [1] * n
    total = 0
    for u in reversed(bfs_order):
        if u != root:
            total += size[u] * (n - size[u])
            size[parent[u]] += size[u]
    mean_dist = total / (n * (n - 1) / 2)
    return height, diameter, mean_dist


def degree_trials(n, trials, seed):
    rng = np.random.default_rng(seed)
    leaf, deg2, deg4p, maxdeg = [], [], [], []
    done = 0
    while done < trials:
        chunk = min(200, trials - done)
        seqs = rng.integers(0, n, size=(chunk, n - 2))
        for seq in seqs:
            deg = degrees_from_prufer(seq, n)
            leaf.append(float(np.mean(deg == 1)))
            deg2.append(float(np.mean(deg == 2)))
            deg4p.append(float(np.mean(deg >= 4)))
            maxdeg.append(float(deg.max()))
        done += chunk
    out = {}
    for name, vals in [("leaf", leaf), ("deg2", deg2), ("deg4p", deg4p),
                       ("maxdeg", maxdeg)]:
        a = np.array(vals)
        out[name + "_mean"] = float(a.mean())
        out[name + "_se"] = float(a.std(ddof=1) / np.sqrt(len(a)))
        out[name + "_median"] = float(np.median(a))
    out.update(kind="degree", n=n, trials=trials, seed=seed)
    print(out, flush=True)
    return out


def distance_trials(n, trials, seed):
    rng = np.random.default_rng(seed)
    heights, diams, means = [], [], []
    for _ in range(trials):
        seq = rng.integers(0, n, size=n - 2)
        edges = prufer_edges(seq, n)
        h, d, m = tree_stats(edges, n)
        heights.append(h)
        diams.append(d)
        means.append(m)
    out = {"kind": "distance", "n": n, "trials": trials, "seed": seed}
    for name, vals in [("height", heights), ("diameter", diams),
                       ("mean_dist", means)]:
        a = np.array(vals, dtype=float)
        out[name + "_mean"] = float(a.mean())
        out[name + "_se"] = float(a.std(ddof=1) / np.sqrt(len(a)))
        out[name + "_median"] = float(np.median(a))
        out[name + "_coeff"] = float(a.mean() / np.sqrt(n))
    print(out, flush=True)
    return out


def main():
    smoke = "--smoke" in sys.argv
    if smoke:
        degree_trials(2000, 40, seed=231)
        distance_trials(2000, 5, seed=232)
        return
    degree_trials(20000, 2000, seed=231)
    degree_trials(20000, 500, seed=999)  # alt-seed headline check
    distance_trials(20000, 120, seed=233)
    degree_trials(2000, 4000, seed=234)  # robustness


if __name__ == "__main__":
    main()
