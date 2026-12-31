"""exp607 transfer E x C: zero-bond rescue in first-passage percolation.

Bond FPP on an (n+1)x(n+1) grid, Exp(1) weights, start (0, n//2),
target (n, n//2). A coupled fraction p of bonds is set to weight 0
(u_e < p). Motif E (small correction rescues) x C (threshold cliff):
does concentrated zeroing beat uniform scaling (1-p), and does the
passage time collapse at the bond-percolation threshold p_c = 1/2?
Robustness: Uniform[0,1] base weights at p=0 and p=0.3.
"""
import heapq
import math
import random
import statistics
import sys


def dijkstra_grid(n, h, v):
    """h[x][y]: bond (x,y)-(x+1,y) for x<n; v[x][y]: bond (x,y)-(x,y+1) for y<n.
    Returns (passage time, geodesic steps) from (0,n//2) to (n,n//2)."""
    W = n + 1
    dist = [math.inf] * (W * W)
    steps = [0] * (W * W)
    start = (n // 2) * W
    target = (n // 2) * W + n
    dist[start] = 0.0
    pq = [(0.0, start)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        if u == target:
            break
        x = u % W
        y = u // W
        su = steps[u] + 1
        if x < n:
            w = u + 1
            nd = d + h[y][x]
            if nd < dist[w]:
                dist[w] = nd
                steps[w] = su
                heapq.heappush(pq, (nd, w))
        if x > 0:
            w = u - 1
            nd = d + h[y][x - 1]
            if nd < dist[w]:
                dist[w] = nd
                steps[w] = su
                heapq.heappush(pq, (nd, w))
        if y < n:
            w = u + W
            nd = d + v[y][x]
            if nd < dist[w]:
                dist[w] = nd
                steps[w] = su
                heapq.heappush(pq, (nd, w))
        if y > 0:
            w = u - W
            nd = d + v[y - 1][x]
            if nd < dist[w]:
                dist[w] = nd
                steps[w] = su
                heapq.heappush(pq, (nd, w))
    return dist[target], steps[target]


def run(n, reps, ps, dist_name, seed):
    rng = random.Random(seed)
    times = {p: [] for p in ps}
    steps = {p: [] for p in ps}
    for _ in range(reps):
        if dist_name == "exp":
            hb = [[rng.expovariate(1.0) for _ in range(n)] for _ in range(n + 1)]
            vb = [[rng.expovariate(1.0) for _ in range(n + 1)] for _ in range(n)]
        else:
            hb = [[rng.random() for _ in range(n)] for _ in range(n + 1)]
            vb = [[rng.random() for _ in range(n + 1)] for _ in range(n)]
        hu = [[rng.random() for _ in range(n)] for _ in range(n + 1)]
        vu = [[rng.random() for _ in range(n + 1)] for _ in range(n)]
        for p in ps:
            h = [[0.0 if hu[y][x] < p else hb[y][x] for x in range(n)]
                 for y in range(n + 1)]
            v = [[0.0 if vu[y][x] < p else vb[y][x] for x in range(n + 1)]
                 for y in range(n)]
            t, s = dijkstra_grid(n, h, v)
            times[p].append(t)
            steps[p].append(s)
    return times, steps


def summ(name, xs):
    m = statistics.mean(xs)
    sd = statistics.pstdev(xs)
    print(f"{name}: mean={m:.4f} median={statistics.median(xs):.4f} "
          f"sd={sd:.4f} se={sd / math.sqrt(len(xs)):.4f} "
          f"mean/median={m / statistics.median(xs):.4f}" if statistics.median(xs) else
          f"{name}: mean={m:.4f} median=0 sd={sd:.4f}")
    return m


def main():
    smoke = "--smoke" in sys.argv
    n = 24 if smoke else 120
    reps = 12 if smoke else 250
    ps = [0.0, 0.1, 0.3, 0.45, 0.55]
    print(f"exp607 FPP rescue n={n} reps={reps}")
    times, steps = run(n, reps, ps, "exp", seed=607001)
    base = summ("exp p=0 T", times[0.0])
    print(f"exp p=0 T/n={base / n:.4f}")
    summ("exp p=0 steps", steps[0.0])
    for p in ps[1:]:
        m = summ(f"exp p={p} T", times[p])
        ratios = [a / b for a, b in zip(times[p], times[0.0])]
        print(f"exp p={p}: ratio_of_means={m / base:.4f} "
              f"mean_paired_ratio={statistics.mean(ratios):.4f} "
              f"uniform_scaling_alt={1 - p:.2f}")
        summ(f"exp p={p} steps", steps[p])
    print(f"steps ratio p0.45/p0={statistics.mean(steps[0.45]) / statistics.mean(steps[0.0]):.4f}")
    t2, _ = run(n, reps, [0.0, 0.3], "uniform", seed=607002)
    m0 = summ("uniform p=0 T", t2[0.0])
    m3 = summ("uniform p=0.3 T", t2[0.3])
    print(f"uniform p=0.3 ratio_of_means={m3 / m0:.4f}")


if __name__ == "__main__":
    main()
