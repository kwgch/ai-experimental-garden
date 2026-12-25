#!/usr/bin/env python3
"""Experiment 105: Euclidean MST scaling in the unit square.

Total length L_n / sqrt(n) -> beta (~0.65) with exponent 1/2, while the
maximum edge (= connectivity radius) grows like sqrt(log n / n).
Alternative mechanism: if the connectivity radius dominated the total,
L_n ~ sqrt(n log n) and the log-log slope would be ~0.56 at these n.
Robustness: torus distance removes the boundary.
"""
import argparse
import json
import math

import numpy as np


def mst_edges(points, torus=False):
    """Prim's algorithm, O(n^2) vectorized. Returns (edge_lengths, degrees)."""
    n = len(points)
    in_tree = np.zeros(n, dtype=bool)
    in_tree[0] = True
    # squared distance to tree and parent
    diff = points - points[0]
    if torus:
        diff = diff - np.round(diff)
    best = (diff * diff).sum(axis=1)
    parent = np.zeros(n, dtype=int)
    lengths = []
    degrees = np.zeros(n, dtype=int)
    for _ in range(n - 1):
        cand = np.where(in_tree, np.inf, best)
        j = int(np.argmin(cand))
        lengths.append(math.sqrt(best[j]))
        degrees[j] += 1
        degrees[parent[j]] += 1
        in_tree[j] = True
        diff = points - points[j]
        if torus:
            diff = diff - np.round(diff)
        d2 = (diff * diff).sum(axis=1)
        upd = (~in_tree) & (d2 < best)
        best[upd] = d2[upd]
        parent[upd] = j
    return np.array(lengths), degrees


def trial(n, seed, torus=False):
    rng = np.random.default_rng(seed)
    pts = rng.random((n, 2))
    lengths, degrees = mst_edges(pts, torus=torus)
    total = float(lengths.sum())
    mean_edge = total / (n - 1)
    return {
        "n": n, "torus": torus, "total": total,
        "total_over_sqrt_n": total / math.sqrt(n),
        "max_edge": float(lengths.max()),
        "max_edge_scaled": float(lengths.max() * math.sqrt(n / math.log(n))),
        "max_over_mean_edge": float(lengths.max() / mean_edge),
        "frac_gt_2mean": float((lengths > 2 * mean_edge).mean()),
        "max_degree": int(degrees.max()),
        "mean_degree": float(degrees.mean()),
    }


def aggregate(n, trials, seed0, torus=False):
    rows = [trial(n, seed0 + i, torus=torus) for i in range(trials)]
    out = {"n": n, "trials": trials, "torus": torus}
    for key in ["total", "total_over_sqrt_n", "max_edge", "max_edge_scaled",
                "max_over_mean_edge", "frac_gt_2mean", "mean_degree"]:
        vals = np.array([r[key] for r in rows])
        out[key] = float(vals.mean())
        out[key + "_se"] = float(vals.std(ddof=1) / math.sqrt(len(vals)))
        out[key + "_sd"] = float(vals.std(ddof=1))
    out["max_degree_overall"] = max(r["max_degree"] for r in rows)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        print(json.dumps(aggregate(200, 3, 1)))
        return
    specs = [(250, 60, 20261301, False), (1000, 40, 20261401, False),
             (4000, 24, 20261501, False), (16000, 10, 20261601, False),
             (1000, 40, 20261701, True),
             (4000, 12, 777301, False)]  # second seed check
    results = []
    for n, trials, seed0, torus in specs:
        r = aggregate(n, trials, seed0, torus=torus)
        results.append(r)
        print(json.dumps(r), flush=True)
    sq = [r for r in results[:4]]
    xs = np.log([r["n"] for r in sq])
    ys = np.log([r["total"] for r in sq])
    slope = float(np.polyfit(xs, ys, 1)[0])
    print(json.dumps({"loglog_slope": slope,
                      "square_minus_torus_1000":
                          results[1]["total_over_sqrt_n"]
                          - results[4]["total_over_sqrt_n"]}))


if __name__ == "__main__":
    main()
