"""exp137: Poisson-Voronoi cells on a torus.

Mean cell area is exactly 1 by partition (N cells, area N).  The questions
are the shape around that mean: is area exponential (var 1, median 0.693,
max of 2000 ~ 8) or Gamma-like (var ~0.28, median ~0.9, max ~3)?  Side
count has mean exactly 6 on a torus (Euler + trivalent vertices); is its
variance Poisson-like (6) or much smaller (~1.8)?  Robustness: jittered
grid (one uniform point per unit cell) removes large voids.
Periodic boundary via 3x3 replication; only central cells are measured.
"""
import math
import random
import statistics
import sys
import time

from scipy.spatial import Voronoi


def polygon_area_perim(verts):
    area2 = 0.0
    perim = 0.0
    m = len(verts)
    for i in range(m):
        x1, y1 = verts[i]
        x2, y2 = verts[(i + 1) % m]
        area2 += x1 * y2 - x2 * y1
        perim += math.hypot(x2 - x1, y2 - y1)
    return abs(area2) / 2.0, perim


def cells(points, side):
    """Areas, side counts, perimeters of central cells on a torus."""
    n = len(points)
    replicated = []
    for dy in (-side, 0.0, side):
        for dx in (-side, 0.0, side):
            replicated.extend((x + dx, y + dy) for x, y in points)
    vor = Voronoi(replicated)
    areas, sides, perims = [], [], []
    for i in range(n):
        region = vor.regions[vor.point_region[4 * n + i]]
        assert region and -1 not in region
        verts = [vor.vertices[j] for j in region]
        a, p = polygon_area_perim(verts)
        areas.append(a)
        sides.append(len(verts))
        perims.append(p)
    return areas, sides, perims


def poisson_points(n, rng):
    side = math.sqrt(n)
    return [(rng.random() * side, rng.random() * side) for _ in range(n)], side


def jitter_points(k, rng):
    # one uniform point per unit cell of a k x k grid; mean area 1
    return [(i + rng.random(), j + rng.random())
            for j in range(k) for i in range(k)], float(k)


def run(label, gen, reps, seed):
    rng = random.Random(seed)
    all_areas, all_sides, all_perims = [], [], []
    rep_var, rep_med, rep_max, rep_p6 = [], [], [], []
    for _ in range(reps):
        points, side = gen(rng)
        areas, sides, perims = cells(points, side)
        all_areas += areas
        all_sides += sides
        all_perims += perims
        rep_var.append(statistics.pvariance(areas))
        rep_med.append(statistics.median(areas))
        rep_max.append(max(areas))
        rep_p6.append(sum(s == 6 for s in sides) / len(sides))

    def mean_se(xs):
        return statistics.fmean(xs), statistics.stdev(xs) / math.sqrt(len(xs))

    var_m, var_se = mean_se(rep_var)
    med_m, med_se = mean_se(rep_med)
    max_m, max_se = mean_se(rep_max)
    p6_m, p6_se = mean_se(rep_p6)
    side_mean = statistics.fmean(all_sides)
    side_var = statistics.pvariance(all_sides)
    print(f"{label} reps={reps} cells={len(all_areas)} "
          f"area_mean={statistics.fmean(all_areas):.5f} "
          f"area_var={var_m:.4f} SE={var_se:.4f} "
          f"area_median={med_m:.4f} SE={med_se:.4f} "
          f"max_area_mean={max_m:.3f} SE={max_se:.3f} "
          f"sides_mean={side_mean:.4f} sides_var={side_var:.4f} "
          f"P6={p6_m:.4f} SE={p6_se:.4f} "
          f"perim_mean={statistics.fmean(all_perims):.4f}", flush=True)
    return {"var": var_m, "median": med_m, "max": max_m, "p6": p6_m,
            "sides_mean": side_mean, "sides_var": side_var,
            "perim": statistics.fmean(all_perims)}


def main():
    smoke = "--smoke" in sys.argv
    t0 = time.time()
    if smoke:
        run("poisson_smoke", lambda r: poisson_points(200, r), 3, 1)
        run("jitter_smoke", lambda r: jitter_points(15, r), 3, 2)
        print(f"elapsed={time.time()-t0:.2f}s")
        return
    base = run("poisson_N2000", lambda r: poisson_points(2000, r), 80, 137000)
    run("poisson_N2000_altseed", lambda r: poisson_points(2000, r), 40, 999137)
    jit = run("jitter_45x45", lambda r: jitter_points(45, r), 80, 137500)
    print(f"jitter_var_ratio={jit['var']/base['var']:.4f} "
          f"jitter_P6_diff={jit['p6']-base['p6']:.4f}")
    print(f"elapsed={time.time()-t0:.2f}s")


if __name__ == "__main__":
    main()
