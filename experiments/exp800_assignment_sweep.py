"""exp800 follow-up: assignment scaling, U^2 costs, rectangular, bottleneck.

Bottleneck: smallest T such that bipartite graph {cost<=T} has a perfect
matching (binary search + augmenting-path matching).
"""
import math
import random
import statistics
import sys

sys.path.insert(0, "/home/hatch/workspace/experimental-garden/experiments")
from exp799_assignment import hungarian, greedy_global, summarize


def has_perfect_matching(cost, T):
    n = len(cost)
    adj = [[j for j in range(n) if cost[i][j] <= T] for i in range(n)]
    match_col = [-1] * n

    def try_augment(i, seen):
        for j in adj[i]:
            if seen[j]:
                continue
            seen[j] = True
            if match_col[j] == -1 or try_augment(match_col[j], seen):
                match_col[j] = i
                return True
        return False

    sys.setrecursionlimit(10000)
    for i in range(n):
        if not try_augment(i, [False] * n):
            return False
    return True


def bottleneck(cost):
    lo, hi = 0.0, 1.0
    for _ in range(30):
        mid = (lo + hi) / 2
        if has_perfect_matching(cost, mid):
            hi = mid
        else:
            lo = mid
    return hi


def main():
    scale = sys.argv[1] if len(sys.argv) > 1 else "full"
    rng = random.Random(800001)
    if scale == "smoke":
        cost = [[rng.random() for _ in range(30)] for _ in range(30)]
        print("smoke opt", hungarian(cost)[0], "bottleneck", bottleneck(cost),
              "greedy", greedy_global(cost))
        return
    # n sweep, uniform optimal + global greedy
    for n, reps in [(10, 2000), (30, 1000), (100, 200), (300, 50)]:
        opt, glo = [], []
        for _ in range(reps):
            cost = [[rng.random() for _ in range(n)] for _ in range(n)]
            opt.append(hungarian(cost)[0])
            glo.append(greedy_global(cost))
        mo = summarize(f"sweep optimal n={n}", opt)
        mg = summarize(f"sweep greedy-global n={n}", glo)
        print(f"n={n}: pi^2/6-mean={math.pi**2/6-mo[0]:.5f} "
              f"greedy/opt={mg[0]/mo[0]:.4f} greedy/ln n={mg[0]/math.log(n):.4f}",
              flush=True)
    # U^2 costs
    opt = []
    for _ in range(400):
        cost = [[rng.random() ** 2 for _ in range(100)] for _ in range(100)]
        opt.append(hungarian(cost)[0])
    summarize("U^2 optimal n=100", opt)
    # rectangular 100x200 and transpose 200x100 (hungarian needs rows<=cols:
    # for 200x100 assign each column to a distinct row = transpose problem)
    for (nr, nc) in [(100, 200), (200, 100)]:
        opt = []
        for _ in range(300):
            cost = [[rng.random() for _ in range(nc)] for _ in range(nr)]
            if nr <= nc:
                opt.append(hungarian(cost)[0])
            else:
                t = [[cost[i][j] for i in range(nr)] for j in range(nc)]
                opt.append(hungarian(t)[0])
        summarize(f"rect {nr}x{nc} optimal", opt)
    # bottleneck vs sum-optimal max edge, same matrices
    bn, mx = [], []
    for _ in range(200):
        cost = [[rng.random() for _ in range(100)] for _ in range(100)]
        bn.append(bottleneck(cost))
        _, col = hungarian(cost)
        mx.append(max(cost[i][col[i]] for i in range(100)))
    mb = summarize("bottleneck n=100", bn)
    mm = summarize("sum-opt max-edge n=100 (paired)", mx)
    print(f"max-edge/bottleneck mean ratio of means={mm[0]/mb[0]:.4f} "
          f"ln100/100={math.log(100)/100:.5f}", flush=True)


if __name__ == "__main__":
    main()
