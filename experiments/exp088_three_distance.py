#!/usr/bin/env python3
"""Exp088: three-distance theorem - gaps of {k*alpha mod 1} vs random points."""
import math
import random
import statistics
import sys


def gaps_from_points(pts):
    s = sorted(pts)
    g = [s[i + 1] - s[i] for i in range(len(s) - 1)]
    g.append(s[0] + 1.0 - s[-1])
    return g


def rotation_gaps(alpha, n):
    return gaps_from_points([(k * alpha) % 1.0 for k in range(n)])


def distinct_count(gaps, tol=1e-7):
    vals = sorted(gaps)
    count = 1
    for a, b in zip(vals, vals[1:]):
        if b - a > tol:
            count += 1
    return count


def summarise(name, alpha, n):
    g = rotation_gaps(alpha, n)
    mx, mn = max(g), min(g)
    med = statistics.median(g)
    print(f"{name} alpha={alpha:.6f} n={n} distinct={distinct_count(g)} "
          f"max*n={mx*n:.4f} min*n={mn*n:.4f} ratio={mx/mn:.4f} "
          f"median*n={med*n:.4f} sum={sum(g):.12f}")
    return mx, mn


def run(seed=20261225):
    golden = (math.sqrt(5) - 1) / 2
    summarise("golden", golden, 1000)
    summarise("golden", golden, 10000)
    summarise("silver", math.sqrt(2) - 1, 1000)
    summarise("e-2", math.e - 2, 1000)
    summarise("pi-3", math.pi - 3, 1000)
    # rational alpha: points collapse onto a lattice (known-answer check)
    summarise("rational 377/610", 377 / 610, 610)
    rng = random.Random(seed)
    n, trials = 1000, 2000
    maxs, ratios, mins = [], [], []
    for _ in range(trials):
        g = gaps_from_points([rng.random() for _ in range(n)])
        maxs.append(max(g) * n)
        mins.append(min(g) * n)
        ratios.append(max(g) / min(g))
    def se(xs):
        return statistics.stdev(xs) / math.sqrt(len(xs))
    print(f"random n={n} trials={trials} mean_max*n={statistics.mean(maxs):.4f} "
          f"se={se(maxs):.4f} mean_min*n={statistics.mean(mins):.6f} "
          f"median_ratio={statistics.median(ratios):.1f} "
          f"mean_ratio={statistics.mean(ratios):.1f}")
    rng2 = random.Random(seed + 1)
    maxs2 = []
    for _ in range(500):
        g = gaps_from_points([rng2.random() for _ in range(n)])
        maxs2.append(max(g) * n)
    print(f"random alt-seed mean_max*n={statistics.mean(maxs2):.4f} se={se(maxs2):.4f}")


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 20261225)
