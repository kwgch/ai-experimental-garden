#!/usr/bin/env python3
"""Transfer F x B: Buffon noodle.

Motif F (universality/invariance, e.g. exp581 Feigenbaum) bet: mean number
of crossings of a curve of length L with parallel lines spacing d=1 is
2L/pi for EVERY shape. Motif B (mean/median separation, e.g. exp601) bet:
P(0 crossings), median and variance separate wildly by shape anyway.
Alternative mechanism: crossings ~ Poisson(2L/pi) for all shapes
(P0=0.148, var=1.91 at L=3) -- predicted to fail per shape.
"""
import math
import random
import statistics


def polyline_length(pts):
    return sum(math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
               for i in range(len(pts) - 1))


def scale_to(pts, L):
    s = L / polyline_length(pts)
    return [(x * s, y * s) for x, y in pts]


def shape(name, L):
    """Polyline of total length exactly L (circle/square closed)."""
    if name == "straight":
        return [(-L / 2, 0.0), (L / 2, 0.0)]
    if name == "circle":
        n = 256
        r = 0.5
        pts = [(r * math.cos(2 * math.pi * i / n), r * math.sin(2 * math.pi * i / n))
               for i in range(n + 1)]
        return scale_to(pts, L)
    if name == "square":
        a = 0.5
        pts = [(-a, -a), (a, -a), (a, a), (-a, a), (-a, -a)]
        return scale_to(pts, L)
    if name == "serpentine":
        # Fold into a 0.3 x 0.3 bundle: horizontal runs of 0.3, tiny steps.
        # Number of runs grows with L so the bundle footprint stays fixed.
        w = 0.3
        runs = max(2, round(L / w))
        pts = []
        for i in range(runs + 1):
            y = -0.15 + 0.3 * i / runs
            x = -w / 2 if i % 2 == 0 else w / 2
            if i == 0:
                pts.append((x, y))
            else:
                pts.append((pts[-1][0], y))  # vertical connector
                pts.append((x, y))
        return scale_to(pts, L)
    raise ValueError(name)


def crossings(pts, theta, offset):
    """Crossings with lines y = integer, after rotating by theta and
    shifting y by offset in [0,1). Counts segment/line intersections."""
    c, s = math.cos(theta), math.sin(theta)
    ys = [x * s + y * c + offset for x, y in pts]
    total = 0
    for a, b in zip(ys, ys[1:]):
        lo, hi = (a, b) if a < b else (b, a)
        # integers strictly between lo and hi (endpoints are measure zero)
        total += max(0, math.ceil(hi - 1e-12) - math.floor(lo + 1e-12) - 1)
    return total


def simulate(name, L, reps, seed):
    rng = random.Random(seed)
    pts = shape(name, L)
    xs = [crossings(pts, rng.uniform(0, 2 * math.pi), rng.random())
          for _ in range(reps)]
    mean = statistics.fmean(xs)
    var = statistics.pvariance(xs)
    return {
        "shape": name, "L": L, "reps": reps,
        "mean": mean, "se": math.sqrt(var / reps),
        "median": statistics.median(xs), "var": var,
        "p0": sum(1 for x in xs if x == 0) / reps,
        "theory_mean": 2 * L / math.pi,
    }


def main():
    for L in (3.0, 1.0):
        for i, name in enumerate(("straight", "circle", "square", "serpentine")):
            r = simulate(name, L, reps=200_000, seed=6430 + i)
            print(f"L={L} {name:11s} mean={r['mean']:.4f} (se {r['se']:.4f}, "
                  f"theory {r['theory_mean']:.4f}) median={r['median']} "
                  f"var={r['var']:.4f} P0={r['p0']:.4f}", flush=True)


if __name__ == "__main__":
    main()
