#!/usr/bin/env python3
"""exp675: Delaunay triangulation of uniform points in a square.

Euler identities T=2n-2-h, E=3n-3-h force mean degree just below 6.
Questions: edge-length mean/median split, max degree, min angles,
boundary (hull-edge) vs interior triangle areas, 6-NN alternative
mechanism, jittered-grid robustness.
"""
import math
import statistics

import numpy as np
from scipy.spatial import Delaunay, cKDTree


def delaunay_stats(pts):
    n = len(pts)
    tri = Delaunay(pts)
    simplices = tri.simplices
    hull_edges = set()
    hull_vertices = set()
    for a, b in tri.convex_hull:
        hull_edges.add((min(a, b), max(a, b)))
        hull_vertices.add(int(a)); hull_vertices.add(int(b))
    edges = set()
    deg = np.zeros(n, dtype=int)
    for s in simplices:
        for i in range(3):
            a, b = int(s[i]), int(s[(i + 1) % 3])
            edges.add((min(a, b), max(a, b)))
    for a, b in edges:
        deg[a] += 1; deg[b] += 1
    edge_len = np.array([np.linalg.norm(pts[a] - pts[b]) for a, b in edges])
    areas, min_angles, boundary_areas, interior_areas = [], [], [], []
    for s in simplices:
        p = pts[s]
        area = abs(np.cross(p[1] - p[0], p[2] - p[0])) / 2.0
        areas.append(area)
        sides = [np.linalg.norm(p[(i + 1) % 3] - p[(i + 2) % 3]) for i in range(3)]
        angs = []
        for i in range(3):
            a, b, c = sides[i], sides[(i + 1) % 3], sides[(i + 2) % 3]
            cosv = max(-1.0, min(1.0, (b * b + c * c - a * a) / (2 * b * c)))
            angs.append(math.degrees(math.acos(cosv)))
        min_angles.append(min(angs))
        sset = [int(x) for x in s]
        is_boundary = any((min(sset[i], sset[(i + 1) % 3]),
                           max(sset[i], sset[(i + 1) % 3])) in hull_edges
                          for i in range(3))
        (boundary_areas if is_boundary else interior_areas).append(area)
    areas = np.array(areas); min_angles = np.array(min_angles)
    return {
        "n": n, "h": len(hull_vertices), "T": len(simplices), "E": len(edges),
        "mean_deg": float(deg.mean()), "deg_sd": float(deg.std()),
        "deg_median": float(np.median(deg)), "max_deg": int(deg.max()),
        "edge_mean": float(edge_len.mean()),
        "edge_median": float(np.median(edge_len)),
        "edge_p99": float(np.quantile(edge_len, 0.99)),
        "area_mean": float(areas.mean()), "area_median": float(np.median(areas)),
        "min_angle_mean": float(min_angles.mean()),
        "min_angle_median": float(np.median(min_angles)),
        "frac_min_angle_lt10": float((min_angles < 10).mean()),
        "boundary_area_mean": float(np.mean(boundary_areas)),
        "interior_area_mean": float(np.mean(interior_areas)),
        "n_boundary_tri": len(boundary_areas),
    }


def knn_edge_mean(pts, k=6):
    tree = cKDTree(pts)
    dists, idx = tree.query(pts, k=k + 1)
    edges = {}
    for i in range(len(pts)):
        for j, d in zip(idx[i][1:], dists[i][1:]):
            edges[(min(i, int(j)), max(i, int(j)))] = float(d)
    vals = list(edges.values())
    return statistics.mean(vals), statistics.median(vals), len(vals)


def jittered_grid(m=45, jitter=0.3, seed=0):
    rng = np.random.default_rng(seed)
    xs, ys = np.meshgrid(np.linspace(0, 1, m), np.linspace(0, 1, m))
    pts = np.column_stack([xs.ravel(), ys.ravel()])
    pts = pts + rng.uniform(-jitter, jitter, pts.shape) / m
    return pts


def summarise(n=2000, reps=200, seed=675):
    rng = np.random.default_rng(seed)
    rows, knn_means = [], []
    for r in range(reps):
        pts = rng.random((n, 2))
        rows.append(delaunay_stats(pts))
        if r < 40:
            knn_means.append(knn_edge_mean(pts)[0])
    agg = {}
    for key in rows[0]:
        vals = [row[key] for row in rows]
        agg[key] = statistics.mean(vals)
        agg[key + "_se"] = (statistics.pstdev(vals) / math.sqrt(reps)
                            if reps > 1 else 0.0)
        agg[key + "_rep_median"] = statistics.median(vals)
    agg["area_ratio"] = agg["boundary_area_mean"] / agg["interior_area_mean"]
    agg["edge_mean_sqrt_n"] = agg["edge_mean"] * math.sqrt(n)
    agg["edge_median_sqrt_n"] = agg["edge_median"] * math.sqrt(n)
    agg["knn6_edge_mean"] = statistics.mean(knn_means)
    agg["delaunay_over_knn6"] = agg["edge_mean"] / agg["knn6_edge_mean"]
    grid = delaunay_stats(jittered_grid(seed=1))
    agg["grid_n"] = grid["n"]; agg["grid_deg_sd"] = grid["deg_sd"]
    agg["grid_mean_deg"] = grid["mean_deg"]
    agg["grid_min_angle_mean"] = grid["min_angle_mean"]
    return agg


if __name__ == "__main__":
    import json, sys
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    print(json.dumps(summarise(reps=reps), indent=1, sort_keys=True))
