#!/usr/bin/env python3
"""2D percolation: site pc~0.5927 vs bond pc=0.5, finite-size sharpening."""
import json
import numpy as np
from scipy import ndimage

CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]])

def spanning_and_largest(grid):
    """grid: bool array. Return (left-right spanning, largest cluster size)."""
    lab, k = ndimage.label(grid, structure=CROSS)
    if k == 0:
        return False, 0
    sizes = np.bincount(lab.ravel(), minlength=k + 1)
    left = set(np.unique(lab[:, 0])) - {0}
    right = set(np.unique(lab[:, -1])) - {0}
    return bool(left & right), int(sizes[1:].max())

def run_site(L, p, trials=2000, seed=5101):
    rng = np.random.default_rng(seed)
    span = 0
    largest = np.empty(trials)
    for t in range(trials):
        s, mx = spanning_and_largest(rng.random((L, L)) < p)
        span += s
        largest[t] = mx / (L * L)
    ph = span / trials
    return {"kind": "site", "L": L, "p": p, "trials": trials,
            "span_prob": ph, "span_se": float(np.sqrt(ph * (1 - ph) / trials)),
            "mean_largest_frac": float(largest.mean()),
            "se_largest_frac": float(largest.std(ddof=1) / np.sqrt(trials))}

def run_bond(L, p, trials=2000, seed=5102):
    """Bond percolation on LxL nodes via union-find over open bonds."""
    rng = np.random.default_rng(seed)
    span = 0
    largest = np.empty(trials)
    for t in range(trials):
        parent = list(range(L * L))
        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
        horiz = rng.random((L, L - 1)) < p   # (i,j)-(i,j+1)
        vert = rng.random((L - 1, L)) < p    # (i,j)-(i+1,j)
        ii, jj = np.nonzero(horiz)
        for i, j in zip(ii.tolist(), jj.tolist()):
            union(i * L + j, i * L + j + 1)
        ii, jj = np.nonzero(vert)
        for i, j in zip(ii.tolist(), jj.tolist()):
            union(i * L + j, (i + 1) * L + j)
        roots = np.array([find(x) for x in range(L * L)])
        left = set(roots[0::L].tolist())
        right = set(roots[L - 1::L].tolist())
        span += bool(left & right)
        _, counts = np.unique(roots, return_counts=True)
        largest[t] = counts.max() / (L * L)
    ph = span / trials
    return {"kind": "bond", "L": L, "p": p, "trials": trials,
            "span_prob": ph, "span_se": float(np.sqrt(ph * (1 - ph) / trials)),
            "mean_largest_frac": float(largest.mean()),
            "se_largest_frac": float(largest.std(ddof=1) / np.sqrt(trials))}

if __name__ == "__main__":
    for args in [(64, 0.50, 2000, 5101), (64, 0.5927, 2000, 5103),
                 (64, 0.70, 2000, 5104), (32, 0.55, 1500, 5105),
                 (128, 0.55, 1500, 5106), (64, 0.5927, 1000, 5191)]:
        print(json.dumps(run_site(*args)))
    print(json.dumps(run_bond(64, 0.50, 2000, 5102)))
    print(json.dumps(run_bond(64, 0.50, 1000, 5192)))
