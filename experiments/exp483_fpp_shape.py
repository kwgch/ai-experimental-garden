#!/usr/bin/env python3
"""exp483: FPP limit-shape anisotropy and convexity gap (theme 7).

Edge weights iid Exp(1) (robustness Uniform[0,2]) on Z^2. One Dijkstra
from origin per rep gives passage times to 6 targets at |v|~160 spanning
0..45 degrees. mu(theta)=mean T/|v|. Convexity gap: midpoint of the
axis and diagonal boundary points (1/mu_axis,0) and
(1/(sqrt2 mu_diag), 1/(sqrt2 mu_diag)); gap = 1 - mu(22.4deg)*|mid|.
Circle => 0.0761, flat edge => 0, L1 diamond diag/axis => sqrt2.
"""
import heapq
import json
import math
import random
import statistics
import sys

X0, X1, Y0, Y1 = -80, 200, -80, 200
W = X1 - X0 + 1
H = Y1 - Y0 + 1
N = W * H
TARGETS = [(160, 0), (152, 51), (148, 61), (143, 71), (133, 89), (113, 113)]


def idx(x, y):
    return (x - X0) * H + (y - Y0)


def make_weights(kind, rng):
    if kind == "const1":
        return [1.0] * N, [1.0] * N
    if kind == "exp":
        log = math.log
        right = [-log(1.0 - rng.random()) for _ in range(N)]
        up = [-log(1.0 - rng.random()) for _ in range(N)]
    elif kind == "uniform":
        right = [2.0 * rng.random() for _ in range(N)]
        up = [2.0 * rng.random() for _ in range(N)]
    else:
        raise ValueError(kind)
    return right, up


def dijkstra_targets(kind, rng, targets=TARGETS):
    right, up = make_weights(kind, rng)
    dist = [math.inf] * N
    done = bytearray(N)
    origin = idx(0, 0)
    dist[origin] = 0.0
    heap = [(0.0, origin)]
    want = {idx(x, y): k for k, (x, y) in enumerate(targets)}
    got = [None] * len(targets)
    remaining = len(targets)
    while heap and remaining:
        d, i = heapq.heappop(heap)
        if done[i]:
            continue
        done[i] = 1
        k = want.get(i)
        if k is not None:
            got[k] = d
            remaining -= 1
            if not remaining:
                break
        x = i // H + X0
        y = i % H + Y0
        if x < X1:
            j = i + H
            nd = d + right[i]
            if nd < dist[j]:
                dist[j] = nd
                heapq.heappush(heap, (nd, j))
        if x > X0:
            j = i - H
            nd = d + right[j]
            if nd < dist[j]:
                dist[j] = nd
                heapq.heappush(heap, (nd, j))
        if y < Y1:
            j = i + 1
            nd = d + up[i]
            if nd < dist[j]:
                dist[j] = nd
                heapq.heappush(heap, (nd, j))
        if y > Y0:
            j = i - 1
            nd = d + up[j]
            if nd < dist[j]:
                dist[j] = nd
                heapq.heappush(heap, (nd, j))
    return got


def convexity_gap(mu_axis, mu_diag, mu_mid):
    ax, ay = 1.0 / mu_axis, 0.0
    dx = dy = 1.0 / (math.sqrt(2.0) * mu_diag)
    mx, my = (ax + dx) / 2.0, (ay + dy) / 2.0
    return 1.0 - mu_mid * math.hypot(mx, my)


def summarize(rows):
    # rows: per-rep mu per target
    mus = [statistics.fmean(col) for col in zip(*rows)]
    sds = [statistics.pstdev(col) for col in zip(*rows)]
    return mus, sds


def bootstrap(rows, seed, reps=2000):
    rng = random.Random(seed)
    n = len(rows)
    stats = {"diag_ratio": [], "spread": [], "gap": []}
    for _ in range(reps):
        sample = [rows[rng.randrange(n)] for _ in range(n)]
        mus, _ = summarize(sample)
        stats["diag_ratio"].append(mus[5] / mus[0])
        stats["spread"].append(max(mus) / min(mus))
        stats["gap"].append(convexity_gap(mus[0], mus[5], mus[2]))
    return {k: statistics.pstdev(v) for k, v in stats.items()}


def run(kind, reps, seed):
    rng = random.Random(seed)
    norms = [math.hypot(x, y) for x, y in TARGETS]
    rows = []
    for _ in range(reps):
        ts = dijkstra_targets(kind, rng)
        rows.append([t / r for t, r in zip(ts, norms)])
    mus, sds = summarize(rows)
    out = {
        "kind": kind, "reps": reps, "seed": seed,
        "targets": TARGETS,
        "angles_deg": [round(math.degrees(math.atan2(y, x)), 2) for x, y in TARGETS],
        "mu": [round(m, 5) for m in mus],
        "mu_se": [round(s / math.sqrt(reps), 5) for s in sds],
        "diag_ratio": round(mus[5] / mus[0], 5),
        "spread_max_min": round(max(mus) / min(mus), 5),
        "argmax_angle": round(math.degrees(math.atan2(*TARGETS[mus.index(max(mus))][::-1])), 2),
        "argmin_angle": round(math.degrees(math.atan2(*TARGETS[mus.index(min(mus))][::-1])), 2),
        "convexity_gap": round(convexity_gap(mus[0], mus[5], mus[2]), 5),
        "bootstrap_se": {k: round(v, 5) for k, v in bootstrap(rows, seed + 1).items()},
    }
    print(json.dumps(out), flush=True)
    return out


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "smoke":
        run("exp", 3, 1)
        run("uniform", 3, 2)
    else:
        run("exp", 64, 20261230)
        run("uniform", 48, 20261231)
