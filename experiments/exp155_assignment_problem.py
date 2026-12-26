"""exp155: random assignment problem optimal cost.

Exp(1) (or Uniform) costs, n x n. Theory: optimal total cost -> pi^2/6
as n grows (constant, not log n), while row-greedy expected cost = H_n.
Alternative mechanism: optimal also grows like log n (greedy-like scale).
Summary quantities separated: mean / median / sd / max used edge.
Position count: n^2 cost entries, n chosen edges.
"""
import math
import random
import statistics
import sys


def hungarian(cost):
    """O(n^3) potentials algorithm. Returns (total, assignment list)."""
    n = len(cost)
    u = [0.0] * (n + 1)
    v = [0.0] * (n + 1)
    p = [0] * (n + 1)      # p[j] = row assigned to column j (1-indexed)
    way = [0] * (n + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [float("inf")] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = float("inf")
            j1 = 0
            row = cost[i0 - 1]
            ui0 = u[i0]
            for j in range(1, n + 1):
                if used[j]:
                    continue
                cur = row[j - 1] - ui0 - v[j]
                if cur < minv[j]:
                    minv[j] = cur
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
    assign = [0] * n
    for j in range(1, n + 1):
        assign[p[j] - 1] = j - 1
    total = sum(cost[i][assign[i]] for i in range(n))
    return total, assign


def greedy(cost):
    n = len(cost)
    used = [False] * n
    total = 0.0
    for i in range(n):
        best_j, best = -1, float("inf")
        for j in range(n):
            if not used[j] and cost[i][j] < best:
                best, best_j = cost[i][j], j
        used[best_j] = True
        total += best
    return total


def run(label, n, reps, seed, dist):
    totals, greedies, maxedges = [], [], []
    for r in range(reps):
        rng = random.Random(seed + r)
        if dist == "exp":
            cost = [[rng.expovariate(1.0) for _ in range(n)] for _ in range(n)]
        else:
            cost = [[rng.random() for _ in range(n)] for _ in range(n)]
        total, assign = hungarian(cost)
        totals.append(total)
        maxedges.append(max(cost[i][assign[i]] for i in range(n)))
        if dist == "exp":
            greedies.append(greedy(cost))
    mean = statistics.mean(totals)
    se = statistics.stdev(totals) / math.sqrt(reps) if reps > 1 else 0.0
    print(f"{label}: n={n} reps={reps} opt_mean={mean:.4f} (SE {se:.4f}) "
          f"median={statistics.median(totals):.4f} "
          f"sd={statistics.stdev(totals):.4f} "
          f"maxedge_mean={statistics.mean(maxedges):.4f} "
          f"maxedge_max={max(maxedges):.4f}", flush=True)
    if greedies:
        gm = statistics.mean(greedies)
        gse = statistics.stdev(greedies) / math.sqrt(reps)
        print(f"{label}: greedy_mean={gm:.4f} (SE {gse:.4f}) "
              f"H_n={sum(1.0/i for i in range(1, n+1)):.4f} "
              f"ratio_greedy/opt={gm/mean:.3f}", flush=True)
    return mean


def main():
    smoke = "--smoke" in sys.argv
    print(f"theory pi^2/6={math.pi**2/6:.4f}", flush=True)
    if smoke:
        run("smoke exp", 30, 5, 155001, "exp")
        run("smoke exp", 120, 2, 155101, "exp")
        return
    run("exp", 30, 400, 155001, "exp")
    run("exp", 60, 200, 155101, "exp")
    run("exp", 120, 80, 155201, "exp")
    run("exp altseed", 120, 40, 777155, "exp")
    run("uniform robustness", 120, 80, 155301, "uniform")


if __name__ == "__main__":
    main()
