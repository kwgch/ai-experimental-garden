#!/usr/bin/env python3
"""exp484: FPP geodesic coalescence vs separation and weight family.

Dijkstra from target (160,0); parent pointers give geodesics from
(0,+-d), d=5,10,20,40, and from (0,0). Merge x = x-coordinate of the
first common node of the two geodesics. Robustness Uniform[0,2].
"""
import heapq
import json
import math
import random
import statistics
import sys

X0, X1, Y0, Y1 = -40, 200, -120, 120
W = X1 - X0 + 1
H = Y1 - Y0 + 1
N = W * H
TARGET = (160, 0)
DS = [5, 10, 20, 40]
SOURCES = [(0, 0)] + [(0, d) for d in DS] + [(0, -d) for d in DS]


def idx(x, y):
    return (x - X0) * H + (y - Y0)


def coords(i):
    return (i // H + X0, i % H + Y0)


def make_weights(kind, rng):
    if kind == "const1":
        return [1.0] * N, [1.0] * N
    if kind == "exp":
        log = math.log
        return ([-log(1.0 - rng.random()) for _ in range(N)],
                [-log(1.0 - rng.random()) for _ in range(N)])
    if kind == "uniform":
        return ([2.0 * rng.random() for _ in range(N)],
                [2.0 * rng.random() for _ in range(N)])
    raise ValueError(kind)


def geodesic_paths(kind, rng):
    right, up = make_weights(kind, rng)
    dist = [math.inf] * N
    parent = [-1] * N
    done = bytearray(N)
    src = idx(*TARGET)
    dist[src] = 0.0
    heap = [(0.0, src)]
    want = {idx(x, y) for x, y in SOURCES}
    remaining = len(want)
    while heap and remaining:
        d, i = heapq.heappop(heap)
        if done[i]:
            continue
        done[i] = 1
        if i in want:
            remaining -= 1
            if not remaining:
                break
        x, y = coords(i)
        nbrs = []
        if x < X1:
            nbrs.append((i + H, right[i]))
        if x > X0:
            nbrs.append((i - H, right[i - H]))
        if y < Y1:
            nbrs.append((i + 1, up[i]))
        if y > Y0:
            nbrs.append((i - 1, up[i - 1]))
        for j, w in nbrs:
            nd = d + w
            if nd < dist[j]:
                dist[j] = nd
                parent[j] = i
                heapq.heappush(heap, (nd, j))
    paths = {}
    for s in SOURCES:
        path = []
        i = idx(*s)
        while i != -1:
            path.append(i)
            if i == src:
                break
            i = parent[i]
        paths[s] = path
    return paths


def merge_info(path_a, path_b):
    set_a = set(path_a)
    for k, node in enumerate(path_b):
        if node in set_a:
            shared = len(path_b) - k
            frac = shared / ((len(path_a) + len(path_b)) / 2.0)
            return coords(node)[0], frac
    return None, 0.0


def run(kind, reps, seed):
    rng = random.Random(seed)
    merge_x = {d: [] for d in DS}
    shared_frac = {d: [] for d in DS}
    max_y = []
    for _ in range(reps):
        paths = geodesic_paths(kind, rng)
        for d in DS:
            mx, frac = merge_info(paths[(0, d)], paths[(0, -d)])
            merge_x[d].append(mx)
            shared_frac[d].append(frac)
        max_y.append(max(abs(coords(i)[1]) for i in paths[(0, 0)]))
    out = {"kind": kind, "reps": reps, "seed": seed, "by_d": {}}
    for d in DS:
        xs = merge_x[d]
        out["by_d"][str(d)] = {
            "p_merge_by80": round(sum(1 for x in xs if x <= 80) / reps, 4),
            "p_se": round(math.sqrt(0.25 / reps), 4),
            "median_merge_x": statistics.median(xs),
            "mean_merge_x": round(statistics.fmean(xs), 2),
            "mean_shared_frac": round(statistics.fmean(shared_frac[d]), 4),
        }
    out["median_max_abs_y"] = statistics.median(max_y)
    out["mean_max_abs_y"] = round(statistics.fmean(max_y), 2)
    out["median_ratio_d40_d10"] = round(
        statistics.median(merge_x[40]) / max(1.0, statistics.median(merge_x[10])), 4)
    print(json.dumps(out), flush=True)
    return out


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "smoke":
        run("exp", 3, 3)
        run("uniform", 3, 4)
    else:
        run("exp", 96, 20261232)
        run("uniform", 64, 20261233)
