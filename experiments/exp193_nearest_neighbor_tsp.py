#!/usr/bin/env python3
"""exp193: nearest-neighbour TSP tour scaling on uniform points.

Remaining-k heuristic: if the k unvisited points were uniform, the typical
nearest-neighbour distance is 1/(2 sqrt(k)); summing k=1..n gives ~sqrt(n)
(constant 1.0), above the optimal BHH constant 0.7124.  Alternative
mechanism: sparse leftovers add a log factor, L ~ sqrt(n log n), so
L(3200)/L(200) would be 4.94 instead of ~4.0.  Centre check: position
count is n points / n tour edges; mean, median, sd and max edge are
reported separately (max edge is an extreme, not the typical edge).
Robustness: torus distance removes the boundary.
"""
import argparse
import itertools
import math
import statistics as st

import numpy as np


def dist_matrix(pts, torus=False):
    d = pts[:, None, :] - pts[None, :, :]
    if torus:
        d = np.abs(d)
        d = np.minimum(d, 1.0 - d)
    return np.sqrt((d * d).sum(axis=2))


def nn_tour(pts, torus=False):
    """Greedy nearest-neighbour tour from point 0. Returns (order, length, max_edge)."""
    n = len(pts)
    unvisited = np.ones(n, dtype=bool)
    unvisited[0] = False
    order = [0]
    cur = 0
    total = 0.0
    max_edge = 0.0
    for _ in range(n - 1):
        delta = np.abs(pts - pts[cur])
        if torus:
            delta = np.minimum(delta, 1.0 - delta)
        dist = np.sqrt((delta * delta).sum(axis=1))
        dist[~unvisited] = np.inf
        nxt = int(np.argmin(dist))
        total += float(dist[nxt])
        max_edge = max(max_edge, float(dist[nxt]))
        unvisited[nxt] = False
        order.append(nxt)
        cur = nxt
    delta = np.abs(pts[order[-1]] - pts[0])
    if torus:
        delta = np.minimum(delta, 1.0 - delta)
    closing = float(np.sqrt((delta * delta).sum()))
    return order, total + closing, max(max_edge, closing)


def tour_length(order, dm):
    return float(sum(dm[order[i], order[(i + 1) % len(order)]]
                     for i in range(len(order))))


def two_opt(order, dm):
    """First/best-improvement 2-opt until no improving reversal."""
    n = len(order)
    tour = list(order)
    improved = True
    while improved:
        improved = False
        for i in range(n - 1):
            a, b = tour[i], tour[i + 1]
            # gain of reversing tour[i+1..j] for j>i+1 (j=n-1 wraps to tour[0])
            js = np.arange(i + 2, n)
            if len(js) == 0:
                continue
            c = np.array([tour[j] for j in js])
            d = np.array([tour[(j + 1) % n] for j in js])
            gain = (dm[a, b] + dm[c, d]) - (dm[a, c] + dm[b, d])
            k = int(np.argmax(gain))
            if gain[k] > 1e-12:
                j = int(js[k])
                tour[i + 1:j + 1] = reversed(tour[i + 1:j + 1])
                improved = True
                break
    return tour, tour_length(tour, dm)


def optimal_tour_length(dm):
    """Held-Karp exact TSP, start fixed at 0, vectorised over subsets."""
    n = len(dm)
    size = 1 << n
    dp = np.full((size, n), np.inf)
    dp[1, 0] = 0.0
    masks_by_size = [[] for _ in range(n + 1)]
    for mask in range(size):
        masks_by_size[bin(mask).count("1")].append(mask)
    for k in range(1, n):
        masks = np.array(masks_by_size[k], dtype=int)
        base = dp[masks]  # (num_masks, n), inf where last not in mask
        for nxt in range(1, n):
            sel = (masks & (1 << nxt)) == 0
            if not sel.any():
                continue
            cand = (base[sel] + dm[:, nxt][None, :]).min(axis=1)
            target = masks[sel] | (1 << nxt)
            dp[target, nxt] = np.minimum(dp[target, nxt], cand)
    full = size - 1
    return float((dp[full] + dm[:, 0]).min())


def brute_tour_length(dm):
    n = len(dm)
    best = math.inf
    for perm in itertools.permutations(range(1, n)):
        order = (0,) + perm
        best = min(best, tour_length(list(order), dm))
    return best


def summarise(name, vals):
    vals = list(vals)
    mean = st.mean(vals)
    se = st.stdev(vals) / math.sqrt(len(vals)) if len(vals) > 1 else 0.0
    print(f"{name}: trials={len(vals)} mean={mean:.6f} se={se:.6f} "
          f"median={st.median(vals):.6f} sd={st.stdev(vals):.6f} "
          f"sd/mean={st.stdev(vals)/mean:.6f} median/mean={st.median(vals)/mean:.6f}")
    return mean


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    scale = 0.05 if args.smoke else 1.0
    rng = np.random.default_rng(193)

    means = {}
    for n, trials in [(200, 200), (800, 80), (3200, 30)]:
        t = max(2, int(trials * scale))
        lengths, max_edges = [], []
        for _ in range(t):
            pts = rng.random((n, 2))
            _, length, max_edge = nn_tour(pts)
            lengths.append(length / math.sqrt(n))
            max_edges.append(max_edge)
        means[n] = summarise(f"NN square n={n} L/sqrt(n)", lengths)
        if n == 800:
            summarise("NN square n=800 max_edge", max_edges)
    print(f"ratio L(3200)/L(200) = {means[3200]*math.sqrt(3200)/(means[200]*math.sqrt(200)):.6f}")
    print(f"constant ratio c3200/c200 = {means[3200]/means[200]:.6f}")

    # separate seed replication at n=800 (noise scale)
    rng2 = np.random.default_rng(193800)
    t = max(2, int(40 * scale))
    lengths = [nn_tour(rng2.random((800, 2)))[1] / math.sqrt(800)
               for _ in range(t)]
    summarise("NN square n=800 L/sqrt(n) alt-seed", lengths)

    # robustness: torus
    t = max(2, int(80 * scale))
    lengths = [nn_tour(rng.random((800, 2)), torus=True)[1] / math.sqrt(800)
               for _ in range(t)]
    torus_mean = summarise("NN torus n=800 L/sqrt(n)", lengths)
    print(f"torus/square ratio = {torus_mean/means[800]:.6f}")

    # 2-opt improvement at n=400
    t = max(2, int(40 * scale))
    ratios = []
    for _ in range(t):
        pts = rng.random((400, 2))
        order, length, _ = nn_tour(pts)
        _, improved = two_opt(order, dist_matrix(pts))
        ratios.append(improved / length)
    summarise("2-opt/NN ratio n=400", ratios)

    # exact optimum comparison at n=14
    t = max(2, int(300 * scale))
    ratios, exact_hits = [], 0
    for _ in range(t):
        pts = rng.random((14, 2))
        _, length, _ = nn_tour(pts)
        opt = optimal_tour_length(dist_matrix(pts))
        ratios.append(length / opt)
        exact_hits += length <= opt + 1e-12
    summarise("NN/optimal ratio n=14", ratios)
    print(f"NN optimal rate n=14 = {exact_hits/t:.6f} ({exact_hits}/{t})")


if __name__ == "__main__":
    main()
