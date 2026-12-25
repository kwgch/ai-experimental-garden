#!/usr/bin/env python3
"""Experiment 098: first-passage percolation fluctuations.

Exponential edge weights on Z^2.  Axis passage (0,0)->(R,0):
mean/R (time constant), sd(T) scaling (KPZ predicts R^(1/3)),
midpoint transversal wandering of the geodesic (R^(2/3)).
Robustness: uniform[0,2] weights (same mean), diagonal target.
Alternative mechanisms: sd saturates (path averaging), wandering
diffusive sqrt(R), mean/R near 1 (detours useless).
"""
import argparse
import heapq
import json
import math

import numpy as np


def dijkstra(hw, vw, W, H, start, target):
    """hw[x][y]: edge (x,y)-(x+1,y), x<W-1. vw[x][y]: (x,y)-(x,y+1), y<H-1.
    Node id = x*H+y. Returns (dist_to_target, parent list)."""
    n = W * H
    dist = [math.inf] * n
    parent = [-1] * n
    dist[start] = 0.0
    heap = [(0.0, start)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist[u]:
            continue
        if u == target:
            break
        x, y = divmod(u, H)
        if x + 1 < W:
            v, w = u + H, hw[x][y]
            if d + w < dist[v]:
                dist[v] = d + w; parent[v] = u
                heapq.heappush(heap, (dist[v], v))
        if x > 0:
            v, w = u - H, hw[x - 1][y]
            if d + w < dist[v]:
                dist[v] = d + w; parent[v] = u
                heapq.heappush(heap, (dist[v], v))
        if y + 1 < H:
            v, w = u + 1, vw[x][y]
            if d + w < dist[v]:
                dist[v] = d + w; parent[v] = u
                heapq.heappush(heap, (dist[v], v))
        if y > 0:
            v, w = u - 1, vw[x][y - 1]
            if d + w < dist[v]:
                dist[v] = d + w; parent[v] = u
                heapq.heappush(heap, (dist[v], v))
    return dist[target], parent


def axis_trial(R, rng, dist_name="exp"):
    yh = max(32, R // 2)
    W, H = R + 1, 2 * yh + 1
    if dist_name == "exp":
        hw = rng.exponential(size=(W - 1, H)).tolist()
        vw = rng.exponential(size=(W, H - 1)).tolist()
    else:  # uniform[0,2], same mean 1
        hw = (2 * rng.random(size=(W - 1, H))).tolist()
        vw = (2 * rng.random(size=(W, H - 1))).tolist()
    start = 0 * H + yh
    target = R * H + yh
    t, parent = dijkstra(hw, vw, W, H, start, target)
    # geodesic: first hitting of column x=R//2, transversal coordinate
    path = []
    u = target
    while u != -1:
        path.append(u)
        u = parent[u]
    path.reverse()
    mid_y = None
    for u in path:
        x, y = divmod(u, H)
        if x >= R // 2:
            mid_y = y - yh
            break
    return t, mid_y, len(path) - 1


def diag_trial(R, rng):
    W = H = R + 1
    hw = rng.exponential(size=(W - 1, H)).tolist()
    vw = rng.exponential(size=(W, H - 1)).tolist()
    t, _ = dijkstra(hw, vw, W, H, 0, R * H + R)
    return t


def summarize(vals):
    n = len(vals)
    mean = sum(vals) / n
    var = sum((v - mean) ** 2 for v in vals) / (n - 1)
    return mean, math.sqrt(var), math.sqrt(var / n)


def run_axis(R, trials, seed, dist_name="exp"):
    rng = np.random.default_rng(seed)
    ts, mids, steps = [], [], []
    for _ in range(trials):
        t, mid_y, st = axis_trial(R, rng, dist_name)
        ts.append(t); mids.append(mid_y); steps.append(st)
    m, sd, se = summarize(ts)
    mm, msd, _ = summarize([float(v) for v in mids])
    sm, _, _ = summarize([float(v) for v in steps])
    return {"kind": "axis", "R": R, "trials": trials, "seed": seed,
            "dist": dist_name, "mean_T": m, "mean_T_over_R": m / R,
            "sd_T": sd, "se_mean": se, "mid_y_mean": mm, "mid_y_sd": msd,
            "mean_steps_over_R": sm / R}


def run_diag(R, trials, seed):
    rng = np.random.default_rng(seed)
    ts = [diag_trial(R, rng) for _ in range(trials)]
    m, sd, se = summarize(ts)
    return {"kind": "diag", "R": R, "trials": trials, "seed": seed,
            "mean_T": m, "mean_T_over_sqrt2R": m / (math.sqrt(2) * R),
            "sd_T": sd, "se_mean": se}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        print(json.dumps(run_axis(16, 5, seed=1)))
        print(json.dumps(run_diag(16, 5, seed=2)))
        return
    for R, trials, seed in [(32, 400, 20261251), (64, 300, 20261252),
                            (128, 200, 20261253), (256, 120, 20261254)]:
        print(json.dumps(run_axis(R, trials, seed)), flush=True)
    print(json.dumps(run_axis(128, 200, 777001)), flush=True)  # alt seed
    print(json.dumps(run_diag(128, 200, 20261255)), flush=True)
    print(json.dumps(run_axis(128, 200, 20261256, "uniform")), flush=True)


if __name__ == "__main__":
    main()
