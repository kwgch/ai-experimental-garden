"""exp224: Efron identity is about missing mass, not missing area.

E[V_n]/n = 1 - E[probability mass of hull of n-1 points].
For uniform domains mass = area/domain area; for Gaussian, mass is
estimated with probe points. exp221 compared V_n/n with missing area
rate of the n-point hull, which carries an n vs n-1 shift.
Centre check: point count n, area vs mass, mean/median/sd split.
"""
import sys

import numpy as np


def hull(points):
    pts = sorted(set(map(tuple, points.tolist())))
    if len(pts) <= 1:
        return np.array(pts, dtype=float)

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
    return np.array(lower[:-1] + upper[:-1], dtype=float)


def polygon_area(h):
    if len(h) < 3:
        return 0.0
    x, y = h[:, 0], h[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def inside_convex(h, probes):
    """h CCW convex polygon, probes (m,2). Returns boolean inside."""
    a = h
    b = np.roll(h, -1, axis=0)
    edge = b - a
    # cross(edge, probe - a) >= 0 for all edges (CCW)
    rel = probes[:, None, :] - a[None, :, :]
    cross = edge[None, :, 0] * rel[:, :, 1] - edge[None, :, 1] * rel[:, :, 0]
    return (cross >= -1e-12).all(axis=1)


def sample(domain, n, rng):
    if domain == "square":
        return rng.random((n, 2))
    if domain == "disk":
        r = np.sqrt(rng.random(n))
        t = rng.random(n) * 2 * np.pi
        return np.column_stack([r * np.cos(t), r * np.sin(t)])
    if domain == "gaussian":
        return rng.standard_normal((n, 2))
    if domain == "triangle":
        u = rng.random((n, 2))
        flip = u.sum(axis=1) > 1
        u[flip] = 1 - u[flip]
        return u
    if domain == "lshape":
        pts = []
        while sum(len(p) for p in pts) < n:
            cand = rng.random((2 * n, 2))
            keep = ~((cand[:, 0] > 0.5) & (cand[:, 1] > 0.5))
            pts.append(cand[keep])
        return np.vstack(pts)[:n]
    raise ValueError(domain)


DOMAIN_AREA = {"square": 1.0, "disk": np.pi, "triangle": 0.5, "lshape": 0.75}


def clip_rect(poly, xmin, ymin, xmax, ymax):
    """Sutherland-Hodgman clip of polygon (list of tuples) to a rectangle."""
    def clip(poly, inside, intersect):
        if not poly:
            return poly
        out = []
        prev = poly[-1]
        for cur in poly:
            if inside(cur):
                if not inside(prev):
                    out.append(intersect(prev, cur))
                out.append(cur)
            elif inside(prev):
                out.append(intersect(prev, cur))
            prev = cur
        return out

    def ix(c):
        return lambda a, b: (c, a[1] + (b[1] - a[1]) * (c - a[0]) / (b[0] - a[0]))

    def iy(c):
        return lambda a, b: (a[0] + (b[0] - a[0]) * (c - a[1]) / (b[1] - a[1]), c)

    poly = clip(poly, lambda p: p[0] >= xmin, ix(xmin))
    poly = clip(poly, lambda p: p[0] <= xmax, ix(xmax))
    poly = clip(poly, lambda p: p[1] >= ymin, iy(ymin))
    poly = clip(poly, lambda p: p[1] <= ymax, iy(ymax))
    return poly


def hull_mass_area(domain, h):
    """Area of hull intersected with domain (mass numerator)."""
    if domain != "lshape":
        return polygon_area(h)
    poly = [tuple(p) for p in h]
    total = 0.0
    for rect in [(0.0, 0.0, 1.0, 0.5), (0.0, 0.5, 0.5, 1.0)]:
        clipped = clip_rect(poly, *rect)
        if len(clipped) >= 3:
            total += polygon_area(np.array(clipped))
    return total


def run(domain, n, trials, rng, probes=0):
    vs, miss_n, miss_nm1, areas = [], [], [], []
    for _ in range(trials):
        pts = sample(domain, n, rng)
        h = hull(pts)
        vs.append(len(h))
        areas.append(polygon_area(h))
        h_prev = hull(pts[:-1])
        if domain == "gaussian":
            pr = rng.standard_normal((probes, 2))
            miss_nm1.append(1.0 - inside_convex(h_prev, pr).mean())
            miss_n.append(np.nan)
        else:
            da = DOMAIN_AREA[domain]
            miss_n.append(1.0 - hull_mass_area(domain, h) / da)
            miss_nm1.append(1.0 - hull_mass_area(domain, h_prev) / da)
    vs = np.array(vs, dtype=float)
    miss_n = np.array(miss_n)
    miss_nm1 = np.array(miss_nm1)
    areas = np.array(areas)
    out = {
        "v_mean": vs.mean(), "v_median": np.median(vs), "v_sd": vs.std(ddof=1),
        "v_over_n": vs.mean() / n,
        "miss_nm1": miss_nm1.mean(),
        "miss_nm1_se": miss_nm1.std(ddof=1) / np.sqrt(trials),
        "diff": vs.mean() / n - miss_nm1.mean(),
        "area_mean": areas.mean(),
    }
    if domain != "gaussian":
        out["miss_n"] = miss_n.mean()
        out["ratio_miss_n"] = miss_n.mean() / (vs.mean() / n)
    return out


def report(label, o):
    print(label, " ".join(f"{k}={v:.5f}" for k, v in o.items()))


def main():
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    rng = np.random.default_rng(224001)
    report("square n=4", run("square", 4, int(200000 * scale), rng))
    report("square n=20", run("square", 20, int(20000 * scale), rng))
    report("square n=200", run("square", 200, int(4000 * scale), rng))
    report("disk n=200", run("disk", 200, int(4000 * scale), rng))
    report("disk n=2000", run("disk", 2000, int(1000 * scale), rng))
    report("gaussian n=200", run("gaussian", 200, int(2000 * scale), rng, probes=2000))
    report("lshape n=2000", run("lshape", 2000, int(1000 * scale), rng))
    report("triangle n=200", run("triangle", 200, int(4000 * scale), rng))


if __name__ == "__main__":
    main()
