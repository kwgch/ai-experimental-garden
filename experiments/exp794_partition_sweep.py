#!/usr/bin/env python3
"""exp794: follow-up to exp793 number partitioning.

- Corrected formula E[D_opt] = 1/(2^n f0(n)) across n=20..36
  (exp793 was off by exactly 2x: sign-flip pairs double-counted).
- KK / greedy median scaling n=16..256.
- Integer weights {1..M}, n=30: P(D_opt<=1) phase transition in M.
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
    bl = bisect_left
    la = len(a)
    for bv in b:
        i = bl(a, target - bv)
        if i < la:
            d = abs(a[i] + bv - target)
            if d < best:
                best = d
        if i > 0:
            d = abs(a[i - 1] + bv - target)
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


def predicted_mean(n):
    sd = math.sqrt(n / 3.0)
    f0 = 1.0 / (sd * math.sqrt(2 * math.pi))
    return 1.0 / (2**n * f0)


def main():
    smoke = "--smoke" in sys.argv
    rng = random.Random(794001)
    scale = 0.02 if smoke else 1.0

    print("== exact D_opt n sweep (uniform) ==")
    means = {}
    pooled = []
    for n, reps in [(20, 400), (24, 400), (28, 300), (32, 200), (36, 80)]:
        reps = max(3, int(reps * scale))
        vals = [optimal_discrepancy([rng.random() for _ in range(n)])
                for _ in range(reps)]
        mean, med = statistics.fmean(vals), statistics.median(vals)
        means[n] = mean
        if n >= 28:
            pooled += [v / med for v in vals]
        print(f"n={n} reps={reps} mean={mean:.6g} median={med:.6g} "
              f"mean/median={mean/med:.4f} obs/pred={mean/predicted_mean(n):.4f}")
    slope = (math.log2(means[36]) - math.log2(means[20])) / 16
    print(f"log2 slope n20->36 = {slope:.4f} (predicted -0.974)")
    pmed = statistics.median(pooled)
    over = sum(1 for v in pooled if v > 3 * pmed) / len(pooled)
    print(f"pooled n28-36 standardized: mean/median="
          f"{statistics.fmean(pooled)/pmed:.4f} P(>3*median)={over:.4f} "
          f"(exponential 1.443 / 0.125)")

    print("== KK / greedy median scaling ==")
    kk_med, gr_med = {}, {}
    for n in (16, 32, 64, 128, 256):
        reps = max(5, int(2000 * scale))
        kk, gr = [], []
        for _ in range(reps):
            xs = [rng.random() for _ in range(n)]
            kk.append(kk_discrepancy(xs))
            gr.append(greedy_discrepancy(xs))
        kk_med[n] = statistics.median(kk)
        gr_med[n] = statistics.median(gr)
        print(f"n={n} KK median={kk_med[n]:.6g} greedy median={gr_med[n]:.6g} "
              f"KK mean={statistics.fmean(kk):.6g}")
    print(f"KK median ratio n256/n16 = {kk_med[256]/kk_med[16]:.6g}")
    print(f"greedy median ratio n256/n16 = {gr_med[256]/gr_med[16]:.4f}")
    for name, med in (("KK", kk_med), ("greedy", gr_med)):
        alpha = -math.log(med[256] / med[16]) / math.log(16)
        print(f"{name} local exponent alpha(16->256) = {alpha:.3f}")

    print("== integer weights P(D_opt<=1), n=30 ==")
    for M in (10**6, 10**8, 10**9, 10**10):
        reps = max(3, int(100 * scale))
        hits = 0
        for _ in range(reps):
            xs = [rng.randint(1, M) for _ in range(30)]
            if optimal_discrepancy(xs) <= 1:
                hits += 1
        lam = 2.72e8 / M
        print(f"M={M:.0e} reps={reps} P(D<=1)={hits/reps:.3f} "
              f"(Poisson pred {1-math.exp(-lam):.3f}, lambda={lam:.4g})")


if __name__ == "__main__":
    main()
