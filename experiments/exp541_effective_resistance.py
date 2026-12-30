#!/usr/bin/env python3
"""Transfer F x J: effective resistance on graphs.

F (universality of parallel-path discount) x J (boundary/bridges decide
the residual), bet on an untouched substrate: unit resistors on edges.
R(a,b) = potential at a with unit current injected a->b (Laplacian solve,
b grounded). Alternative mechanism: R = shortest-path distance (no discount).
Robustness: C100 + 5 random chords (small-component J perturbation).
"""
import numpy as np


def resistance(n, edges, a, b):
    L = np.zeros((n, n))
    for u, v in edges:
        L[u, u] += 1; L[v, v] += 1; L[u, v] -= 1; L[v, u] -= 1
    keep = [i for i in range(n) if i != b]
    rhs = np.zeros(n - 1); rhs[keep.index(a)] = 1.0
    x = np.linalg.solve(L[np.ix_(keep, keep)], rhs)
    return float(x[keep.index(a)])


def complete(n): return [(i, j) for i in range(n) for j in range(i + 1, n)]
def cycle(n): return [(i, (i + 1) % n) for i in range(n)]
def path(n): return [(i, i + 1) for i in range(n - 1)]


def grid(L):
    idx = lambda r, c: r * L + c
    e = []
    for r in range(L):
        for c in range(L):
            if r + 1 < L: e.append((idx(r, c), idx(r + 1, c)))
            if c + 1 < L: e.append((idx(r, c), idx(r, c + 1)))
    return L * L, e, idx


def main():
    r_k = resistance(100, complete(100), 0, 1)
    r_c = resistance(100, cycle(100), 0, 50)
    r_p = resistance(100, path(100), 0, 99)
    print(f"K100 R={r_k:.6f} dist/R={1/r_k:.3f}", flush=True)
    print(f"C100 antipode R={r_c:.6f} dist/R={50/r_c:.3f}", flush=True)
    print(f"P100 R={r_p:.6f} dist/R={99/r_p:.3f}", flush=True)
    n, e, idx = grid(31)
    r_center = resistance(n, e, idx(15, 15), idx(15, 16))
    print(f"grid31 center-neighbor R={r_center:.6f}", flush=True)
    r_corner = resistance(n, e, idx(0, 0), idx(30, 30))
    print(f"grid31 corner-corner R={r_corner:.6f} dist/R={60/r_corner:.3f}", flush=True)
    # robustness: cycle + 5 random chords, median over seeds (mean also: skew check)
    vals = []
    for seed in range(40):
        rng = np.random.default_rng(seed)
        chords = set()
        while len(chords) < 5:
            u, v = int(rng.integers(100)), int(rng.integers(100))
            if u != v and abs(u - v) not in (1, 99):
                chords.add((min(u, v), max(u, v)))
        vals.append(resistance(100, cycle(100) + sorted(chords), 0, 50))
    vals = np.array(vals)
    print(f"C100+5chords antipode R median={np.median(vals):.4f} mean={vals.mean():.4f} "
          f"sd={vals.std(ddof=1):.4f} se_mean={vals.std(ddof=1)/np.sqrt(len(vals)):.4f} "
          f"min={vals.min():.4f} max={vals.max():.4f} n=40", flush=True)


if __name__ == "__main__":
    main()
