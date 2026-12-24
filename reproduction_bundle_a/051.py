#!/usr/bin/env python3
"""Independent site and bond percolation reproduction; print Markdown."""

import math
import numpy as np
import scipy
from scipy import ndimage


def sample(kind, L, p, rng):
    if kind == "site":
        grid = rng.random((L, L)) < p
        labels, _ = ndimage.label(grid)
        counts = np.bincount(labels.ravel())
        counts[0] = 0
        left, right = labels[:, 0], labels[:, -1]
    else:
        # Node pixels at even/even positions, edge pixels between them.
        grid = np.zeros((2*L-1, 2*L-1), dtype=bool)
        grid[::2, ::2] = True
        grid[::2, 1::2] = rng.random((L, L-1)) < p
        grid[1::2, ::2] = rng.random((L-1, L)) < p
        labels, _ = ndimage.label(grid)
        nodes = labels[::2, ::2]
        counts = np.bincount(nodes.ravel())
        counts[0] = 0
        left, right = nodes[:, 0], nodes[:, -1]
    left = np.unique(left[left != 0])
    right = np.unique(right[right != 0])
    spans = np.intersect1d(left, right, assume_unique=True).size > 0
    return int(spans), counts.max() / (L * L)


def main():
    print("## Experiment 051: site and bond percolation\n")
    print(f"NumPy {np.__version__}, SciPy {scipy.__version__}; NumPy `Generator(PCG64)` with a fresh seed per condition. Per trial site draws L×L uniforms in row-major order; bond draws all L×(L−1) horizontal uniforms row-major, then (L−1)×L vertical uniforms row-major. Threshold is U<p. `scipy.ndimage.label` uses 4-neighbour connectivity. For bonds, an expanded lattice labels open edges and nodes, but cluster sizes count only node pixels. Empty site grids give largest fraction 0. Spanning SE = sqrt(p̂(1−p̂)/n); mean-fraction SE = sample SD (ddof=1)/sqrt(n).")
    print("\n| Kind | L | p | n | Seed | spanning ± SE | largest fraction ± SE |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    conditions = [
        ("site", 64, .50, 2000), ("site", 64, .5927, 2000),
        ("site", 64, .70, 2000), ("site", 32, .55, 1500),
        ("site", 128, .55, 1500), ("site", 64, .5927, 1000),
        ("bond", 64, .50, 2000), ("bond", 64, .50, 1000),
    ]
    for seed, (kind, L, p, n) in enumerate(conditions, 5101):
        rng = np.random.default_rng(seed)
        values = np.array([sample(kind, L, p, rng) for _ in range(n)])
        span, size = values.mean(axis=0)
        print(f"| {kind} | {L} | {p} | {n} | {seed} | {span:.6f} ± {math.sqrt(span*(1-span)/n):.6f} | {size:.6f} ± {values[:, 1].std(ddof=1)/math.sqrt(n):.6f} |")


if __name__ == "__main__":
    main()
