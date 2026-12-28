#!/usr/bin/env python3
"""exp397: does the loser tree (exactly ceil(log2 k) comparisons per
output) always beat a binary heap in k-way merge?

Heap replace-root sift-down costs 2 comparisons per level descended
(smaller-child + vs replacement), but levels descended depend on the
replacement key's rank among run heads.  Uniform Poisson runs: pilot
k=64 heap 9.22 comps/out (levels 4.13) vs loser 6; k=256 heap 13.07
vs loser 8.  A hot run (rate hot, others 1) supplies share
hot/(hot+k-1) of outputs with small gaps, so sift shallows: pilot
k=64 hot=63 (share 0.50) heap 6.32, hot=90 (0.59) 5.63, hot=200
(0.76) 4.17 -- crossover share in [0.5, 0.7].  Sequential disjoint
runs: replacement stays smallest, heap 2 comps/out, levels 0.
Alternative mechanism: heap always descends log2 k levels, costing
2*log2 k, loser wins 2x at every skew and never flips.
Centre check: k, N, reps explicit; comps/out mean with rep_sd,
levels mean, hot share checked against rate formula.
"""
import heapq
import math
import os
import random
from statistics import mean, pstdev

SCALE = float(os.environ.get("SCALE", "1"))


def loser_comps(k):
    return math.ceil(math.log2(k)) if k > 1 else 0


def heap_merge(k, hot, n_out, seed):
    """Poisson runs (exp gaps), run0 rate=hot. Returns dict of means."""
    rng = random.Random(seed)
    rates = [hot] + [1.0] * (k - 1)
    arr = [(rng.expovariate(rates[i]), i) for i in range(k)]
    heapq.heapify(arr)
    comps = levels = hot_wins = 0
    for _ in range(n_out):
        key, run = arr[0]
        hot_wins += run == 0
        x = (key + rng.expovariate(rates[run]), run)
        i = 0
        while True:
            left = 2 * i + 1
            if left >= k:
                break
            child = left
            if left + 1 < k:
                comps += 1
                if arr[left + 1][0] < arr[left][0]:
                    child = left + 1
            comps += 1
            if arr[child][0] < x[0]:
                arr[i] = arr[child]
                i = child
                levels += 1
            else:
                break
        arr[i] = x
    return {"comps": comps / n_out, "levels": levels / n_out,
            "hot_share": hot_wins / n_out}


def sequential_merge(k, run_len, seed=0):
    """Finite disjoint runs: run i keys in [i, i+1). Heap comps/out
    over the first run's outputs (replacement always smallest)."""
    rng = random.Random(seed)
    runs = [sorted(i + rng.random() for _ in range(run_len))
            for i in range(k)]
    pos = [1] * k
    arr = [(runs[i][0], i) for i in range(k)]
    heapq.heapify(arr)
    comps = levels = out = 0
    while pos[0] <= run_len and out < run_len:
        key, run = arr[0]
        out += 1
        if pos[run] < run_len:
            x = (runs[run][pos[run]], run)
            pos[run] += 1
        else:
            x = (float("inf"), run)
        i = 0
        while True:
            left = 2 * i + 1
            if left >= k:
                break
            child = left
            if left + 1 < k:
                comps += 1
                if arr[left + 1][0] < arr[left][0]:
                    child = left + 1
            comps += 1
            if arr[child][0] < x[0]:
                arr[i] = arr[child]
                i = child
                levels += 1
            else:
                break
        arr[i] = x
        if run != 0:
            break
    return {"comps": comps / out, "levels": levels / out, "out": out}


def condition(k, hot, n_out, reps, seed0):
    rows = [heap_merge(k, hot, n_out, seed0 + r) for r in range(reps)]
    lc = loser_comps(k)
    print(f"k={k} hot={hot} share_theory={hot/(hot+k-1):.3f} "
          f"heap_comps={mean(r['comps'] for r in rows):.3f}"
          f"(sd{pstdev([r['comps'] for r in rows]):.3f}) "
          f"levels={mean(r['levels'] for r in rows):.3f} "
          f"hot_share={mean(r['hot_share'] for r in rows):.3f} "
          f"loser={lc} ratio={mean(r['comps'] for r in rows)/lc:.3f}",
          flush=True)
    return rows


def main():
    n = max(2000, int(200000 * SCALE))
    reps = 3
    for k in (16, 64, 100, 256):
        condition(k, 1.0, n, reps, 39700 + k)
    for hot in (10.0, 63.0, 90.0, 126.0, 200.0, 1000.0):
        condition(64, hot, n, reps, 39800 + int(hot))
    condition(256, 1000.0, n, reps, 39900)
    seq = sequential_merge(64, max(100, int(20000 * SCALE)))
    print(f"sequential k=64 heap_comps={seq['comps']:.3f} "
          f"levels={seq['levels']:.3f} out={seq['out']} loser=6 "
          f"ratio={seq['comps']/6:.3f}", flush=True)


if __name__ == "__main__":
    main()
