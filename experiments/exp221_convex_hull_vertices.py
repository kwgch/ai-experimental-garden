"""exp221: convex hull vertex counts by domain boundary type.

Polygon (square/triangle/rectangle): E[vertices] ~ (2r/3) ln n.
Disk: ~ c n^(1/3). Gaussian: ~ sqrt(log n) scale.
Alternative: domain-independent sqrt(n) or log n growth.
Centre check: n points, hull area vs domain area, mean/median/sd split.
"""
import math
import sys

import numpy as np


def hull(points):
    """Monotone chain. points: (n,2) array. Returns hull vertex array."""
    pts = sorted(set(map(tuple, points.tolist())))
    if len(pts) <= 1:
        return np.array(pts)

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
    return np.array(lower[:-1] + upper[:-1])


def polygon_area(h):
    if len(h) < 3:
        return 0.0
    x, y = h[:, 0], h[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def sample(domain, n, rng):
    if domain == "square":
        return rng.random((n, 2))
    if domain == "rectangle":
        p = rng.random((n, 2)); p[:, 0] *= 4.0
        return p
    if domain == "triangle":
        # uniform in right triangle via reflection of square
        p = rng.random((n, 2))
        flip = p.sum(axis=1) > 1.0
        p[flip] = 1.0 - p[flip]
        return p
    if domain == "disk":
        r = np.sqrt(rng.random(n)); th = rng.random(n) * 2 * np.pi
        return np.column_stack([r * np.cos(th), r * np.sin(th)])
    if domain == "gaussian":
        return rng.standard_normal((n, 2))
    raise ValueError(domain)


DOMAIN_AREA = {"square": 1.0, "rectangle": 4.0, "triangle": 0.5,
               "disk": math.pi, "gaussian": None}


def run(domain, n, trials, seed):
    rng = np.random.default_rng(seed)
    verts, areas = [], []
    for _ in range(trials):
        h = hull(sample(domain, n, rng))
        verts.append(len(h)); areas.append(polygon_area(h))
    v = np.array(verts, dtype=float); a = np.array(areas)
    se = v.std(ddof=1) / math.sqrt(trials)
    print(f"{domain} n={n} trials={trials}: vertices mean={v.mean():.3f} "
          f"SE={se:.3f} median={np.median(v):.1f} sd={v.std(ddof=1):.3f} "
          f"sd/mean={v.std(ddof=1)/v.mean():.3f} coeff/ln n={v.mean()/math.log(n):.3f} "
          f"mean/n^(1/3)={v.mean()/n**(1/3):.3f}")
    da = DOMAIN_AREA[domain]
    if da:
        miss = da - a
        print(f"  area mean={a.mean():.6f} missing={miss.mean():.6f} "
              f"n*missing/ln n={n*miss.mean()/math.log(n):.3f} "
              f"missing/domain={miss.mean()/da:.6f}")
    return v


def main():
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    t_big = max(10, int(200 * scale))
    t_small = max(10, int(400 * scale))
    sq_small = run("square", 2000, t_small, 221001)
    sq = run("square", 20000, t_big, 221002)
    sq2 = run("square", 20000, t_big // 2, 221102)
    print(f"square seed2 mean={sq2.mean():.3f} (seed diff {sq.mean()-sq2.mean():+.3f})")
    run("triangle", 20000, t_big, 221003)
    dk_small = run("disk", 2000, t_small, 221004)
    dk = run("disk", 20000, t_big, 221005)
    print(f"disk ratio 20000/2000 = {dk.mean()/dk_small.mean():.3f} "
          f"(power pred {10**(1/3):.3f}, log pred {math.log(20000)/math.log(2000):.3f})")
    print(f"square ratio 20000/2000 = {sq.mean()/sq_small.mean():.3f} "
          f"(log pred {math.log(20000)/math.log(2000):.3f})")
    run("gaussian", 20000, t_big, 221006)
    rect = run("rectangle", 20000, t_big, 221007)
    print(f"rectangle/square ratio = {rect.mean()/sq.mean():.3f}")


if __name__ == "__main__":
    main()
