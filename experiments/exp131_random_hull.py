#!/usr/bin/env python3
"""Exp131: random convex hull in polygon vs disk.

Polygon (r sides): E[vertices] ~ (2r/3) log n, missing area ~ (log n)/n.
Disk: E[vertices] ~ c n^(1/3), missing area ~ n^(-2/3).
Mean and median reported separately (vertex count is light-tailed).
"""
import math
import random
import sys


def hull(points):
    """Monotone chain; returns hull vertices CCW without duplicate last."""
    pts = sorted(set(points))
    if len(pts) <= 1:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def polygon_area(verts):
    s = 0.0
    for i in range(len(verts)):
        x1, y1 = verts[i]
        x2, y2 = verts[(i + 1) % len(verts)]
        s += x1 * y2 - x2 * y1
    return abs(s) / 2.0


def sample_square(n, rng):
    return [(rng.random(), rng.random()) for _ in range(n)]


def sample_disk(n, rng):
    pts = []
    for _ in range(n):
        r = math.sqrt(rng.random())
        th = 2 * math.pi * rng.random()
        pts.append((r * math.cos(th), r * math.sin(th)))
    return pts


def sample_triangle(n, rng):
    # Uniform in triangle (0,0),(1,0),(0,1), area 0.5.
    pts = []
    for _ in range(n):
        a, b = rng.random(), rng.random()
        if a + b > 1:
            a, b = 1 - a, 1 - b
        pts.append((a, b))
    return pts


def quantile(sorted_vals, q):
    idx = min(len(sorted_vals) - 1, max(0, int(q * len(sorted_vals))))
    return sorted_vals[idx]


def run(label, sampler, domain_area, n, trials, seed):
    rng = random.Random(seed)
    vs, miss = [], []
    for _ in range(trials):
        h = hull(sampler(n, rng))
        vs.append(len(h))
        miss.append(domain_area - polygon_area(h))
    mv = sum(vs) / trials
    mm = sum(miss) / trials
    sv = sorted(vs)
    sd_v = math.sqrt(sum((v - mv) ** 2 for v in vs) / trials)
    sd_m = math.sqrt(sum((x - mm) ** 2 for x in miss) / trials)
    print(f"[{label}] n={n} trials={trials} Vmean={mv:.3f} Vmed={quantile(sv,0.5)} "
          f"Vsd={sd_v:.3f} Vse={sd_v/math.sqrt(trials):.3f} "
          f"miss_mean={mm:.6f} miss_med={quantile(sorted(miss),0.5):.6f} "
          f"miss_se={sd_m/math.sqrt(trials):.6f}", flush=True)
    return mv, mm


def main():
    smoke = "--smoke" in sys.argv
    scale = 20 if smoke else 1
    t = lambda x: max(x // scale, 5)
    run("square", sample_square, 1.0, 100, t(2000), 131100)
    run("square", sample_square, 1.0, 1000, t(1000), 1311000)
    run("square", sample_square, 1.0, 10000, t(300), 13110000)
    run("square-seed2", sample_square, 1.0, 10000, t(150), 131999)
    run("disk", sample_disk, math.pi, 1000, t(1000), 1312000)
    run("disk", sample_disk, math.pi, 10000, t(300), 13120000)
    run("triangle", sample_triangle, 0.5, 1000, t(1000), 1313000)
    run("triangle", sample_triangle, 0.5, 10000, t(300), 13130000)


if __name__ == "__main__":
    main()
