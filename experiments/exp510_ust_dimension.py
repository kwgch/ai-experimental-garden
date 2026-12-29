#!/usr/bin/env python3
"""exp510 follow-up: UST leaf fraction / max degree / diameter across
substrates at similar n: path (n=256), 2D grid L=16, 3D grid L=6,
complete graph (Cayley, via Pruefer)."""
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp509_transfer_gj_ust import wilson, degrees, diameter, summarize


def grid3d_adj(L):
    adj = []
    for z in range(L):
        for y in range(L):
            for x in range(L):
                nb = []
                for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0),
                                   (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                    nx, ny, nz = x + dx, y + dy, z + dz
                    if 0 <= nx < L and 0 <= ny < L and 0 <= nz < L:
                        nb.append((nz * L + ny) * L + nx)
                adj.append(nb)
    return adj


def cayley_degrees(n, rng):
    deg = [1] * n
    for _ in range(n - 2):
        deg[rng.randrange(n)] += 1
    return deg


def main():
    # path graph: UST is the path itself
    print("path n=256 leaf_all:", 2 / 256, "maxdeg: 2 diameter: 255")
    # 3D grid L=6
    L = 6
    n = L ** 3
    adj = grid3d_adj(L)
    interior = []
    for z in range(1, L - 1):
        for y in range(1, L - 1):
            for x in range(1, L - 1):
                interior.append((z * L + y) * L + x)
    rng = random.Random(51001)
    leaf_all, leaf_int, maxdeg, diams = [], [], [], []
    for _ in range(300):
        edges = wilson(adj, rng)
        deg = degrees(n, edges)
        leaf_all.append(sum(d == 1 for d in deg) / n)
        leaf_int.append(sum(deg[i] == 1 for i in interior) / len(interior))
        maxdeg.append(max(deg))
        diams.append(diameter(n, edges))
    print(f"3d L=6 n={n} trials=300")
    print("  leaf_all:", summarize(leaf_all))
    print("  leaf_int:", summarize(leaf_int))
    print("  p_max6:", sum(d == 6 for d in maxdeg) / len(maxdeg),
          "maxdeg_mean:", statistics.mean(maxdeg))
    print("  diameter:", summarize(diams), "median:", statistics.median(diams))
    # complete graph n=256 via Pruefer (exact UST)
    rng = random.Random(51002)
    leaf, maxdeg = [], []
    for _ in range(2000):
        deg = cayley_degrees(256, rng)
        leaf.append(sum(d == 1 for d in deg) / 256)
        maxdeg.append(max(deg))
    print("complete n=256 trials=2000")
    print("  leaf_all:", summarize(leaf))
    print("  maxdeg_mean:", summarize(maxdeg),
          "median:", statistics.median(maxdeg))


if __name__ == "__main__":
    main()
