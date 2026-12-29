#!/usr/bin/env python3
"""exp488: bond percolation on binary tree; pc=1/2 < pu=1 boundary clusters."""
import random, statistics, sys
from collections import Counter

def tree_trial(D, p, rng):
    """Nodes heap-indexed 1..2^(D+1)-1; leaves are depth D."""
    N = 2 ** (D + 1) - 1
    parent = list(range(N + 1)); size = [1] * (N + 1)
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for i in range(2, N + 1):
        if rng.random() < p:
            ra, rb = find(i), find(i // 2)
            if ra != rb:
                if size[ra] < size[rb]: ra, rb = rb, ra
                parent[rb] = ra; size[ra] += size[rb]
    leaves = range(2 ** D, 2 ** (D + 1))
    leaf_roots = Counter(find(i) for i in leaves)
    boundary_large = sum(1 for r in leaf_roots if size[r] >= 20)
    largest_root = max((r for r in range(1, N + 1) if parent[r] == r),
                       key=lambda r: size[r])
    return dict(boundary_large=boundary_large, largest=size[largest_root],
                largest_leaf_frac=leaf_roots.get(largest_root, 0) / 2 ** D)

def main():
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    rng = random.Random(488)
    res = {}
    for D, trials in [(10, 500), (12, 300), (14, 150)]:
        trials = max(20, int(trials * scale))
        for p in (0.4, 0.55, 0.7, 0.85):
            rows = [tree_trial(D, p, rng) for _ in range(trials)]
            bl = [r["boundary_large"] for r in rows]
            res[(D, p)] = statistics.mean(bl)
            print(f"D={D} p={p} trials={trials} boundary_large={statistics.mean(bl):.1f}"
                  f"(se {statistics.stdev(bl)/trials**0.5:.1f}) "
                  f"largest={statistics.mean(r['largest'] for r in rows):.1f} "
                  f"largest_leaf_frac={statistics.mean(r['largest_leaf_frac'] for r in rows):.4f}",
                  flush=True)
    print(f"boundary_large ratio D14/D10 p0.7={res[(14,0.7)]/res[(10,0.7)]:.2f} (pred 16)")
    print(f"boundary_large ratio p0.85/p0.7 D12={res[(12,0.85)]/res[(12,0.7)]:.3f}")

if __name__ == "__main__":
    main()
