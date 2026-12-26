#!/usr/bin/env python3
"""exp185: closest-pair distance among n random points.

Pair count M=n(n-1)/2 times ball area pi r^2 (2D torus) sets the scale:
r=x/n gives expected close pairs -> pi x^2/2, so n*dmin is Rayleigh-like
with mean 1/sqrt(2), not the typical nearest-neighbour scale 1/sqrt(n).
1D circle: mean min gap = 1/n^2 exactly. 3D torus: n^(2/3)*dmin Weibull.
Clustered density f: scale shrinks by sqrt(int f^2).
"""
import math
import random
import statistics as st


def min_pair_torus(points, dim):
    """Exact closest pair on unit torus via grid hashing.

    Cell width starts at ~4*n^(-2/dim); if no pair is found within the
    cell width, widen (halve cell count) and retry, so the result is exact.
    """
    n = len(points)
    scale = n ** (-2.0 / dim)
    m = max(3, int(1.0 / (4.0 * scale)))
    while True:
        width = 1.0 / m
        grid = {}
        best2 = width * width  # only pairs closer than width are certified
        found = False
        for i, p in enumerate(points):
            cell = tuple(int(p[d] * m) % m for d in range(dim))
            # neighbour cells (unique when m small)
            neigh = [()]
            for d in range(dim):
                neigh = [c + ((cell[d] + off) % m,) for c in neigh
                         for off in (-1, 0, 1)]
            for c in set(neigh):
                for j in grid.get(c, ()):
                    q = points[j]
                    d2 = 0.0
                    for d in range(dim):
                        dd = abs(p[d] - q[d])
                        dd = min(dd, 1.0 - dd)
                        d2 += dd * dd
                    if d2 < best2:
                        best2 = d2
                        found = True
            grid.setdefault(cell, []).append(i)
        if found or m <= 3:
            if found:
                return math.sqrt(best2)
            # m<=3 grid searched everything within width>=1/3; brute force
            best = 1.0
            for i in range(n):
                for j in range(i + 1, n):
                    d2 = 0.0
                    for d in range(dim):
                        dd = abs(points[i][d] - points[j][d])
                        dd = min(dd, 1.0 - dd)
                        d2 += dd * dd
                    best = min(best, math.sqrt(d2))
            return best
        m = max(3, m // 2)


def brute_min_pair_torus(points, dim):
    n = len(points)
    best = 1.0
    for i in range(n):
        for j in range(i + 1, n):
            d2 = 0.0
            for d in range(dim):
                dd = abs(points[i][d] - points[j][d])
                dd = min(dd, 1.0 - dd)
                d2 += dd * dd
            best = min(best, math.sqrt(d2))
    return best


def min_gap_circle(xs):
    xs = sorted(xs)
    n = len(xs)
    return min((xs[(i + 1) % n] - xs[i]) % 1.0 for i in range(n))


def stats(vals):
    mu = st.mean(vals)
    sd = st.pstdev(vals)
    return mu, st.median(vals), sd, sd / math.sqrt(len(vals))


def run_2d(n, trials, seed):
    rng = random.Random(seed)
    out = []
    for _ in range(trials):
        pts = [(rng.random(), rng.random()) for _ in range(n)]
        out.append(n * min_pair_torus(pts, 2))
    return out


def run_3d(n, trials, seed):
    rng = random.Random(seed)
    out = []
    for _ in range(trials):
        pts = [(rng.random(), rng.random(), rng.random()) for _ in range(n)]
        out.append(n ** (2.0 / 3.0) * min_pair_torus(pts, 3))
    return out


def run_1d(n, trials, seed):
    rng = random.Random(seed)
    return [n * n * min_gap_circle([rng.random() for _ in range(n)])
            for _ in range(trials)]


def run_cluster(n, trials, seed):
    rng = random.Random(seed)
    out = []
    for _ in range(trials):
        pts = []
        for _ in range(n):
            if rng.random() < 0.5:
                pts.append((rng.random(), rng.random()))
            else:
                pts.append((rng.gauss(0.5, 0.05) % 1.0,
                            rng.gauss(0.5, 0.05) % 1.0))
        out.append(n * min_pair_torus(pts, 2))
    return out


def main():
    for n, trials, seed in [(500, 2000, 18501), (2000, 2000, 18502),
                            (8000, 1000, 18503)]:
        v = run_2d(n, trials, seed)
        mu, med, sd, se = stats(v)
        p_gt1 = sum(1 for x in v if x > 1.0) / len(v)
        print(f"2D torus n={n} trials={trials} mean={mu:.4f} (SE {se:.4f}) "
              f"median={med:.4f} sd={sd:.4f} P(>1)={p_gt1:.4f}", flush=True)
    v = run_2d(2000, 1000, 18599)
    mu, med, sd, se = stats(v)
    print(f"2D torus n=2000 alt-seed mean={mu:.4f} (SE {se:.4f}) "
          f"median={med:.4f} sd={sd:.4f}", flush=True)
    v = run_1d(2000, 2000, 18504)
    mu, med, sd, se = stats(v)
    print(f"1D circle n=2000 mean n^2*dmin={mu:.4f} (SE {se:.4f}) "
          f"median={med:.4f} sd={sd:.4f}", flush=True)
    v = run_3d(2000, 1000, 18505)
    mu, med, sd, se = stats(v)
    print(f"3D torus n=2000 mean n^(2/3)*dmin={mu:.4f} (SE {se:.4f}) "
          f"median={med:.4f} sd={sd:.4f}", flush=True)
    v = run_cluster(2000, 1000, 18506)
    mu, med, sd, se = stats(v)
    print(f"cluster mixture n=2000 mean n*dmin={mu:.4f} (SE {se:.4f}) "
          f"median={med:.4f} sd={sd:.4f}", flush=True)
    print("theory: 2D mean 0.7071 median 0.6643 sd 0.3696 P(>1) 0.2079; "
          "1D mean 1; 3D mean 0.6979 median 0.6917; cluster mean 0.2396")


if __name__ == "__main__":
    main()
