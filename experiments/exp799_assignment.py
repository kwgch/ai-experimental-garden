"""exp799: random assignment problem, optimal vs greedy total cost.

n x n iid costs. Optimal via Hungarian (potentials, O(n^3)).
Sequential greedy: rows in order take cheapest remaining column;
E[total] = sum_{k=1}^n 1/(k+1) = H_{n+1}-1 exactly for Uniform.
Global greedy: edges in increasing order, adopt if row/col free.
Alternative mechanism: Exp(1) costs (same density 1 at 0).
Robustness: n=30.
"""
import math
import random
import statistics
import sys


def hungarian(cost):
    """Min-cost assignment, rows <= cols. Returns (total, col_of_row)."""
    n = len(cost)
    m = len(cost[0])
    assert n <= m
    INF = float("inf")
    u = [0.0] * (n + 1)
    v = [0.0] * (m + 1)
    p = [0] * (m + 1)      # p[j] = row matched to col j (1-indexed), 0 = free
    way = [0] * (m + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [INF] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            row = cost[i0 - 1]
            delta = INF
            j1 = -1
            ui0 = u[i0]
            for j in range(1, m + 1):
                if used[j]:
                    continue
                cur = row[j - 1] - ui0 - v[j]
                if cur < minv[j]:
                    minv[j] = cur
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j
            for j in range(m + 1):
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
    col_of_row = [-1] * n
    for j in range(1, m + 1):
        if p[j]:
            col_of_row[p[j] - 1] = j - 1
    total = sum(cost[i][col_of_row[i]] for i in range(n))
    return total, col_of_row


def greedy_sequential(cost):
    n = len(cost)
    free = [True] * n
    total = 0.0
    for i in range(n):
        row = cost[i]
        best_j, best = -1, float("inf")
        for j in range(n):
            if free[j] and row[j] < best:
                best, best_j = row[j], j
        free[best_j] = False
        total += best
    return total


def greedy_global(cost):
    n = len(cost)
    edges = sorted((cost[i][j], i, j) for i in range(n) for j in range(n))
    row_used = [False] * n
    col_used = [False] * n
    total, taken = 0.0, 0
    for c, i, j in edges:
        if not row_used[i] and not col_used[j]:
            row_used[i] = col_used[j] = True
            total += c
            taken += 1
            if taken == n:
                break
    return total


def summarize(name, xs):
    mean = statistics.fmean(xs)
    med = statistics.median(xs)
    sd = statistics.pstdev(xs)
    se = sd / math.sqrt(len(xs))
    print(f"{name}: reps={len(xs)} mean={mean:.5f} (SE {se:.5f}) "
          f"median={med:.5f} sd={sd:.5f} min={min(xs):.4f} max={max(xs):.4f}",
          flush=True)
    return mean, med, sd


def run(n, reps, rng, label, gen, with_greedy=False):
    opt, seq, glo, maxedge, rowmin_frac = [], [], [], [], []
    for _ in range(reps):
        cost = [[gen(rng) for _ in range(n)] for _ in range(n)]
        total, col = hungarian(cost)
        opt.append(total)
        maxedge.append(max(cost[i][col[i]] for i in range(n)))
        rowmin_frac.append(
            sum(1 for i in range(n) if col[i] == min(range(n), key=lambda j: cost[i][j])) / n)
        if with_greedy:
            seq.append(greedy_sequential(cost))
            glo.append(greedy_global(cost))
    m_opt = summarize(f"{label} optimal n={n}", opt)
    summarize(f"{label} max-edge n={n}", maxedge)
    summarize(f"{label} row-min-frac n={n}", rowmin_frac)
    if with_greedy:
        m_seq = summarize(f"{label} greedy-seq n={n}", seq)
        m_glo = summarize(f"{label} greedy-global n={n}", glo)
        print(f"{label} ratios: seq/opt={m_seq[0]/m_opt[0]:.4f} "
              f"global/opt={m_glo[0]/m_opt[0]:.4f} "
              f"exact seq mean H_{n+1}-1={sum(1/k for k in range(1, n+2))-1:.5f}",
              flush=True)
    return m_opt


def main():
    scale = sys.argv[1] if len(sys.argv) > 1 else "full"
    rng = random.Random(799001)
    if scale == "smoke":
        run(30, 20, rng, "uniform", lambda r: r.random(), with_greedy=True)
        return
    run(100, 400, rng, "uniform", lambda r: r.random(), with_greedy=True)
    run(100, 400, rng, "exp1", lambda r: r.expovariate(1.0))
    run(30, 400, rng, "uniform", lambda r: r.random())
    print(f"pi^2/6={math.pi**2/6:.6f}")


if __name__ == "__main__":
    main()
