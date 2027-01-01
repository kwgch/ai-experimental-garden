#!/usr/bin/env python3
"""exp793: number partitioning optimal discrepancy vs greedy/KK/random.

n=30 iid Uniform[0,1]: exact optimum via meet-in-the-middle.
Hypothesis: sign sums near 0 form a Poisson point process, so D_opt is
exponential-like with mean 1/(2^(n+1) f_S(0)) = 3.69e-9, mean/median 1.443.
Greedy LPT and KK differencing stay polynomially large.
Robustness: Exp(1) weights n=30, Uniform n=24.
"""
import heapq
import math
import random
import statistics
import sys
from bisect import bisect_left


def subset_sums(xs):
    sums = [0.0]
    for x in xs:
        sums += [s + x for s in sums]
    return sums


def optimal_discrepancy(xs):
    n = len(xs)
    a = subset_sums(xs[: n // 2])
    b = subset_sums(xs[n // 2 :])
    a.sort()
    target = sum(xs) / 2.0
    best = float("inf")
    for bv in b:
        need = target - bv
        i = bisect_left(a, need)
        for j in (i - 1, i):
            if 0 <= j < len(a):
                d = abs(a[j] + bv - target)
                if d < best:
                    best = d
    return 2.0 * best


def greedy_discrepancy(xs):
    lo = hi = 0.0
    for x in sorted(xs, reverse=True):
        if lo <= hi:
            lo += x
        else:
            hi += x
    return abs(hi - lo)


def kk_discrepancy(xs):
    heap = [-x for x in xs]
    heapq.heapify(heap)
    while len(heap) > 1:
        a = -heapq.heappop(heap)
        b = -heapq.heappop(heap)
        heapq.heappush(heap, -(a - b))
    return -heap[0]


def summarize(name, vals):
    mean = statistics.fmean(vals)
    med = statistics.median(vals)
    sv = sorted(vals)
    q10 = sv[int(0.10 * len(sv))]
    q90 = sv[int(0.90 * len(sv))]
    se = statistics.pstdev(vals) / math.sqrt(len(vals)) if len(vals) > 1 else 0.0
    print(
        f"{name}: reps={len(vals)} mean={mean:.6g} (SE {se:.3g}) median={med:.6g} "
        f"mean/median={mean/med:.4f} q10={q10:.6g} q90={q90:.6g} max={sv[-1]:.6g}"
    )
    return mean, med


def run(label, n, gen, reps, rng, heuristics=False):
    d_opt, d_greedy, d_kk, d_rand = [], [], [], []
    for _ in range(reps):
        xs = [gen(rng) for _ in range(n)]
        d_opt.append(optimal_discrepancy(xs))
        if heuristics:
            d_greedy.append(greedy_discrepancy(xs))
            d_kk.append(kk_discrepancy(xs))
            for _ in range(50):
                s = sum(x if rng.random() < 0.5 else -x for x in xs)
                d_rand.append(abs(s))
    mean, med = summarize(f"{label} D_opt", d_opt)
    over = sum(1 for d in d_opt if d > 3 * med) / len(d_opt)
    print(f"{label} P(D_opt > 3*median) = {over:.4f} (exponential predicts 0.125)")
    if heuristics:
        _, gmed = summarize(f"{label} greedy", d_greedy)
        _, kmed = summarize(f"{label} KK", d_kk)
        summarize(f"{label} random-sign |S|", d_rand)
        print(f"{label} greedy_median/D_opt_median = {gmed/med:.6g}")
        print(f"{label} KK_median/greedy_median = {kmed/gmed:.4f}")
    return mean, med


def main():
    smoke = "--smoke" in sys.argv
    reps = 5 if smoke else 400
    rng = random.Random(793001)
    m30, _ = run("uniform n30", 30, lambda r: r.random(), reps, rng, heuristics=True)
    mexp, _ = run("exp n30", 30, lambda r: r.expovariate(1.0), reps, rng)
    m24, _ = run("uniform n24", 24, lambda r: r.random(), reps, rng)
    print(f"ratio exp/uniform D_opt mean = {mexp/m30:.4f} (predicted 2.449)")
    print(f"ratio n24/n30 D_opt mean = {m24/m30:.4f} (predicted 57.24)")


if __name__ == "__main__":
    main()
