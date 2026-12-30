#!/usr/bin/env python3
"""exp585: Poisson-Voronoi typical cell -- mean sides 6 (Euler) but how
wide are sides/area, and does Lewis' law A_n ~ (n-2)/4 hold?

Alternative mechanism: jittered square lattice (sigma=0.3) -- order should
kill area variance while Euler mean sides stays 6. Robustness: lambda=4
(scale invariance, CV^2 must not move). Cells computed exactly by
half-plane (bisector) clipping of a polygon, neighbors sorted by distance
with early stop when d/2 >= max vertex radius. Central crop avoids
boundary truncation. Mean vs median area reported (heavy-ish tail).
"""
import math
import statistics

import numpy as np


def clip(poly, qx, qy):
    """Keep part of poly closer to origin than to (qx,qy)."""
    mx, my = qx / 2.0, qy / 2.0
    out = []
    n = len(poly)
    for i in range(n):
        ax, ay = poly[i]
        bx, by = poly[(i + 1) % n]
        da = (ax - mx) * qx + (ay - my) * qy
        db = (bx - mx) * qx + (by - my) * qy
        if da <= 0:
            out.append((ax, ay))
        if (da < 0 < db) or (db < 0 < da):
            t = da / (da - db)
            out.append((ax + t * (bx - ax), ay + t * (by - ay)))
    return out


def clean(poly, eps=1e-9):
    out = []
    for p in poly:
        if not out or abs(p[0] - out[-1][0]) > eps or abs(p[1] - out[-1][1]) > eps:
            out.append(p)
    if len(out) > 1 and abs(out[0][0] - out[-1][0]) <= eps \
            and abs(out[0][1] - out[-1][1]) <= eps:
        out.pop()
    return out


def cell(neighbors, box=12.0):
    """Voronoi cell of origin given relative neighbor coords sorted by dist.
    Returns (polygon, processed_neighbor_indices)."""
    poly = [(-box, -box), (box, -box), (box, box), (-box, box)]
    processed = []
    for idx, (qx, qy) in enumerate(neighbors):
        d = math.hypot(qx, qy)
        rmax = max(math.hypot(x, y) for x, y in poly)
        if d / 2.0 >= rmax and rmax < box * 0.99:
            break
        poly = clean(clip(poly, qx, qy))
        processed.append(idx)
        if not poly:
            break
    return poly, processed


def polygon_stats(poly):
    """area, perimeter, sides (edges > 1e-7), centroid."""
    area2 = 0.0
    per = 0.0
    sides = 0
    cx = cy = 0.0
    n = len(poly)
    for i in range(n):
        ax, ay = poly[i]
        bx, by = poly[(i + 1) % n]
        cross = ax * by - bx * ay
        area2 += cross
        cx += (ax + bx) * cross
        cy += (ay + by) * cross
        e = math.hypot(bx - ax, by - ay)
        per += e
        if e > 1e-7:
            sides += 1
    area = abs(area2) / 2.0
    if area > 0:
        cx /= 3.0 * area2
        cy /= 3.0 * area2
    return area, per, sides, (cx, cy)


def cells_for(points, lo, hi, radius):
    """Cells for seeds inside [lo,hi]^2. points: list[(x,y)].
    Returns list of dicts with seed index and stats + neighbor seed indices
    that share an edge (bisector carries a final edge segment)."""
    bucket = {}
    bs = 2.0
    for i, (x, y) in enumerate(points):
        bucket.setdefault((int(x // bs), int(y // bs)), []).append(i)
    out = []
    for i, (x, y) in enumerate(points):
        if not (lo <= x <= hi and lo <= y <= hi):
            continue
        cand = []
        gx, gy = int(x // bs), int(y // bs)
        span = int(radius // bs) + 1
        for dx in range(-span, span + 1):
            for dy in range(-span, span + 1):
                for j in bucket.get((gx + dx, gy + dy), ()):
                    if j == i:
                        continue
                    qx, qy = points[j][0] - x, points[j][1] - y
                    if qx * qx + qy * qy <= radius * radius:
                        cand.append((qx * qx + qy * qy, j, qx, qy))
        cand.sort()
        neigh = [(qx, qy) for _, _, qx, qy in cand]
        poly, processed = cell(neigh)
        area, per, sides, cent = polygon_stats(poly)
        # edge-sharing neighbors: >=2 vertices on their bisector, segment>eps
        sharing = []
        for pi in processed:
            _, j, qx, qy = cand[pi]
            mx, my = qx / 2.0, qy / 2.0
            on = [(px, py) for px, py in poly
                  if abs((px - mx) * qx + (py - my) * qy) < 1e-7]
            if len(on) >= 2:
                seg = max(math.hypot(a[0] - b[0], a[1] - b[1])
                          for a in on for b in on)
                if seg > 1e-7:
                    sharing.append(j)
        out.append(dict(seed=i, area=area, per=per, sides=sides,
                        cent=cent, sharing=sharing,
                        rmax=max(math.hypot(px, py) for px, py in poly)))
    return out


def poisson_points(rng, lam, L):
    n = rng.poisson(lam * L * L)
    pts = rng.random((n, 2)) * L
    return [(float(x), float(y)) for x, y in pts]


def jitter_points(rng, L, sigma=0.3):
    pts = []
    for gx in range(int(L)):
        for gy in range(int(L)):
            pts.append((gx + 0.5 + rng.normal(0, sigma),
                        gy + 0.5 + rng.normal(0, sigma)))
    return pts


def summarize(cells):
    areas = [c["area"] for c in cells]
    sides = [c["sides"] for c in cells]
    ma = statistics.fmean(areas)
    ms = statistics.fmean(sides)
    va = statistics.pvariance(areas)
    vs = statistics.pvariance(sides)
    cov = statistics.fmean([(a - ma) * (s - ms) for a, s in zip(areas, sides)])
    cond = {}
    for s in range(3, 13):
        v = [a for a, ss in zip(areas, sides) if ss == s]
        if v:
            cond[s] = (len(v), statistics.fmean(v) / ma)
    return dict(
        n=len(cells), mean_area=ma, median_area=statistics.median(areas),
        cv2=va / ma**2, mean_sides=ms, var_sides=vs,
        corr=cov / math.sqrt(va * vs) if va > 0 and vs > 0 else 0.0,
        p_gt2=sum(1 for a in areas if a > 2 * ma) / len(areas),
        max_area=max(areas) / ma, cond=cond,
        rmax=max(c["rmax"] for c in cells))


def run(kind, reps=24, seed0=585000):
    per_rep = []
    pooled = []
    for r in range(reps):
        rng = np.random.default_rng(seed0 + r)
        if kind == "poisson1":
            pts = poisson_points(rng, 1.0, 40.0)
            cells = cells_for(pts, 10.0, 30.0, 6.0)
        elif kind == "poisson4":
            pts = poisson_points(rng, 4.0, 20.0)
            cells = cells_for(pts, 5.0, 15.0, 3.0)
        elif kind == "jitter":
            pts = jitter_points(rng, 40)
            cells = cells_for(pts, 10.0, 30.0, 6.0)
        else:
            raise ValueError(kind)
        per_rep.append(summarize(cells))
        pooled.extend(cells)
        print(f"{kind} rep{r} cells={len(cells)} "
              f"cv2={per_rep[-1]['cv2']:.4f} mean_sides={per_rep[-1]['mean_sides']:.4f}",
              flush=True)
    s = summarize(pooled)
    s["cv2_se"] = statistics.pstdev([p["cv2"] for p in per_rep]) / math.sqrt(reps)
    s["mean_sides_se"] = statistics.pstdev(
        [p["mean_sides"] for p in per_rep]) / math.sqrt(reps)
    return s


def main():
    for kind in ("poisson1", "jitter", "poisson4"):
        s = run(kind)
        print(f"RESULT {kind}: n={s['n']} mean_area={s['mean_area']:.4f} "
              f"median/mean={s['median_area']/s['mean_area']:.4f} "
              f"cv2={s['cv2']:.4f}(se{s['cv2_se']:.4f}) "
              f"mean_sides={s['mean_sides']:.4f}(se{s['mean_sides_se']:.4f}) "
              f"var_sides={s['var_sides']:.4f} corr={s['corr']:.4f} "
              f"p_gt2={s['p_gt2']:.4f} max/mean={s['max_area']:.3f} "
              f"rmax={s['rmax']:.3f}")
        print(f"  cond A_n/mean: " + " ".join(
            f"n={k}:{v[1]:.3f}({v[0]})" for k, v in sorted(s["cond"].items())))


if __name__ == "__main__":
    main()
