"""exp140 (Uncertainty141): is the Poisson-Voronoi max cell area heavier
tailed than a variance-matched Gamma?

Gamma(shape=1/0.2783, scale=0.2783) independent-max means: N=500/2000/8000
-> 3.39/3.86/4.32; tail P(A>3.5)=0.00082, P(A>4)=0.000187.
Alternative: exponential area (max ~ ln N + gamma ~ 8.2 at N=2000).
Torus via 3x3 replication, central cells only. Positions = N cells;
summaries: max mean/median/sd and pooled tail probabilities separate.
Robustness: jittered grid (voids removed).
"""
import math
import random
import statistics
import sys
import time

from scipy.spatial import Voronoi
from scipy.stats import gamma as gamma_dist

VAR = 0.2783


def polygon_area(verts):
    area2 = 0.0
    m = len(verts)
    for i in range(m):
        x1, y1 = verts[i]
        x2, y2 = verts[(i + 1) % m]
        area2 += x1 * y2 - x2 * y1
    return abs(area2) / 2.0


def cell_areas(points, side):
    n = len(points)
    replicated = []
    for dy in (-side, 0.0, side):
        for dx in (-side, 0.0, side):
            replicated.extend((x + dx, y + dy) for x, y in points)
    vor = Voronoi(replicated)
    areas = []
    for i in range(n):
        region = vor.regions[vor.point_region[4 * n + i]]
        assert region and -1 not in region
        areas.append(polygon_area([vor.vertices[j] for j in region]))
    return areas


def gamma_max_mean(n):
    k, th = 1.0 / VAR, VAR
    # E[max] = integral_0^inf (1-(1-S(x))^n) dx, trapezoid
    total, steps, hi = 0.0, 4000, 12.0
    for i in range(steps + 1):
        x = hi * i / steps
        w = 0.5 if i in (0, steps) else 1.0
        total += w * (1.0 - (1.0 - gamma_dist.sf(x, k, scale=th)) ** n)
    return total * hi / steps


def run_poisson(n, reps, seed, label, pool=False):
    rng = random.Random(seed)
    side = math.sqrt(n)
    maxima, pooled = [], []
    for _ in range(reps):
        pts = [(rng.random() * side, rng.random() * side) for _ in range(n)]
        areas = cell_areas(pts, side)
        maxima.append(max(areas))
        if pool:
            pooled += areas
    mm = statistics.fmean(maxima)
    mse = statistics.stdev(maxima) / math.sqrt(reps)
    extra = ""
    if pool:
        for thr in (3.0, 3.5, 4.0, 4.5):
            p = sum(a > thr for a in pooled) / len(pooled)
            g = gamma_dist.sf(thr, 1.0 / VAR, scale=VAR)
            extra += f" P>{thr}={p:.6f}(gamma{g:.6f},ratio{p/g:.3f})"
    print(f"{label} N={n} reps={reps} max_mean={mm:.3f} SE={mse:.3f} "
          f"max_median={statistics.median(maxima):.3f} "
          f"max_sd={statistics.stdev(maxima):.3f} "
          f"gamma_max_mean={gamma_max_mean(n):.3f} ratio={mm/gamma_max_mean(n):.3f}"
          f"{extra}", flush=True)
    return mm


def run_jitter(k, reps, seed):
    rng = random.Random(seed)
    maxima = []
    for _ in range(reps):
        pts = [(i + rng.random(), j + rng.random())
               for j in range(k) for i in range(k)]
        maxima.append(max(cell_areas(pts, float(k))))
    print(f"jitter {k}x{k} reps={reps} max_mean={statistics.fmean(maxima):.3f} "
          f"SE={statistics.stdev(maxima)/math.sqrt(reps):.3f} "
          f"max_median={statistics.median(maxima):.3f}", flush=True)


def main():
    t0 = time.time()
    if "--smoke" in sys.argv:
        run_poisson(200, 3, 1, "smoke")
        run_jitter(10, 3, 2)
        print(f"elapsed={time.time()-t0:.2f}s")
        return
    run_poisson(500, 160, 140000, "small")
    run_poisson(2000, 120, 140500, "main", pool=True)
    run_poisson(2000, 60, 999140, "altseed")
    run_poisson(8000, 40, 141000, "large")
    run_jitter(45, 60, 141500)
    print(f"elapsed={time.time()-t0:.2f}s")


if __name__ == "__main__":
    main()
