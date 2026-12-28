#!/usr/bin/env python3
"""exp412 (follow-up, Uncertainty399): loser tree vs heap beyond
comparison count -- writes and distinct cache lines, and the
bottom-up (hole) heap variant.

Same merge trace replayed through four structures, counting
comparisons, array writes, and distinct cache lines touched
(16-byte entries, 64-byte lines = 4 entries/line).
Pilot (N=50k, reps3): k64 uniform std comps 9.216 writes 5.123
lines 5.701 vs loser 6/7/6; bottom-up 6.915/6.984/6.317.
k256 uniform std 13.058/7.031/8.560 vs loser 8/9/8; bottom-up
8.978/8.996/9.273.  Hot63 k64 std 6.348 lines 3.754, bottom-up
comps 8.365.  Hot200 std 4.171, bottom-up 9.262.
Alternative mechanism: bottom-up sift (1 comp/level down + short
sift-up) recovers loser-tree efficiency and adapts to skew.
Centre check: k, N, reps explicit; means with rep_sd; loser tree
counts are exact constants (sd 0) as a structural check.
"""
import heapq
import os
import random
from statistics import mean, pstdev

SCALE = float(os.environ.get("SCALE", "1"))


def make_trace(k, hot, n_out, seed):
    rng = random.Random(seed)
    rates = [hot] + [1.0] * (k - 1)
    keys = [rng.expovariate(rates[i]) for i in range(k)]
    arr = [(keys[i], i) for i in range(k)]
    heapq.heapify(arr)
    steps = []
    for _ in range(n_out):
        key, run = arr[0]
        nk = key + rng.expovariate(rates[run])
        steps.append((run, nk))
        heapq.heapreplace(arr, (nk, run))
    return keys, steps


def sequential_trace(k, run_len, seed=0):
    rng = random.Random(seed)
    runs = [sorted(i + rng.random() for _ in range(run_len))
            for i in range(k)]
    keys = [runs[i][0] for i in range(k)]
    steps = [(0, runs[0][i]) for i in range(1, run_len)]
    return keys, steps


def replay_heap(k, keys, steps, variant):
    arr = [(keys[i], i) for i in range(k)]
    heapq.heapify(arr)
    comps = writes = lines = 0
    for run, nk in steps:
        assert arr[0][1] == run
        x = (nk, run)
        touched = {0}
        if variant == "std":
            i = 0
            while True:
                left = 2 * i + 1
                if left >= k:
                    break
                child = left
                touched.add(left // 4)
                if left + 1 < k:
                    comps += 1
                    touched.add((left + 1) // 4)
                    if arr[left + 1][0] < arr[left][0]:
                        child = left + 1
                comps += 1
                if arr[child][0] < x[0]:
                    arr[i] = arr[child]
                    writes += 1
                    touched.add(i // 4)
                    i = child
                else:
                    break
            arr[i] = x
            writes += 1
            touched.add(i // 4)
        elif variant == "bottomup":
            i = 0
            while True:
                left = 2 * i + 1
                if left >= k:
                    break
                child = left
                touched.add(left // 4)
                if left + 1 < k:
                    comps += 1
                    touched.add((left + 1) // 4)
                    if arr[left + 1][0] < arr[left][0]:
                        child = left + 1
                arr[i] = arr[child]
                writes += 1
                touched.add(i // 4)
                i = child
            while i > 0:
                p = (i - 1) // 2
                comps += 1
                touched.add(p // 4)
                if x[0] < arr[p][0]:
                    arr[i] = arr[p]
                    writes += 1
                    touched.add(i // 4)
                    i = p
                else:
                    break
            arr[i] = x
            writes += 1
            touched.add(i // 4)
        else:
            raise ValueError(variant)
        lines += len(touched)
    n = len(steps)
    return comps / n, writes / n, lines / n


def replay_tree(k, keys, steps, variant):
    size = 1
    while size < k:
        size *= 2
    inf = float("inf")
    tree = [None] * (2 * size)
    for i in range(size):
        tree[size + i] = (keys[i], i) if i < k else (inf, i)
    for i in range(size - 1, 0, -1):
        tree[i] = min(tree[2 * i], tree[2 * i + 1])
    comps = writes = lines = 0
    for run, nk in steps:
        assert tree[1][1] == run
        x = (nk, run)
        touched = set()
        if variant == "winner":
            i = size + run
            tree[i] = x
            writes += 1
            touched.add(i // 4)
            i //= 2
            while i >= 1:
                comps += 1
                touched.add((2 * i) // 4)
                touched.add((2 * i + 1) // 4)
                touched.add(i // 4)
                w = min(tree[2 * i], tree[2 * i + 1])
                if w != tree[i]:
                    tree[i] = w
                    writes += 1
                i //= 2
        elif variant == "loser":
            # Maintain subtree winners in tree[] for sibling lookup;
            # count loser-array writes (one per level) + leaf write.
            i = size + run
            tree[i] = x
            writes += 1
            touched.add(i // 4)
            cand = x
            node = i // 2
            while node >= 1:
                sib = tree[2 * node + 1] if i == 2 * node else tree[2 * node]
                comps += 1
                touched.add(node // 4)
                writes += 1  # store loser at node
                cand = min(cand, sib)
                tree[node] = cand
                i = node
                node //= 2
        else:
            raise ValueError(variant)
        lines += len(touched)
    n = len(steps)
    return comps / n, writes / n, lines / n


VARIANTS = [("std", replay_heap), ("bottomup", replay_heap),
            ("winner", replay_tree), ("loser", replay_tree)]


def condition(k, hot, n_out, reps, seed0):
    rows = {name: [] for name, _ in VARIANTS}
    for r in range(reps):
        keys, steps = make_trace(k, hot, n_out, seed0 + r)
        for name, fn in VARIANTS:
            rows[name].append(fn(k, keys, steps, name))
    for name, _ in VARIANTS:
        rs = rows[name]
        print(f"k={k} hot={hot} {name} comps={mean(x[0] for x in rs):.3f}"
              f"(sd{pstdev([x[0] for x in rs]):.3f}) "
              f"writes={mean(x[1] for x in rs):.3f} "
              f"lines={mean(x[2] for x in rs):.3f}"
              f"(sd{pstdev([x[2] for x in rs]):.3f})", flush=True)
    return rows


def main():
    n = max(2000, int(80000 * SCALE))
    reps = 4
    condition(64, 1.0, n, reps, 412000)
    condition(256, 1.0, n, reps, 412100)
    condition(64, 63.0, n, reps, 412200)
    condition(64, 200.0, n, reps, 412300)
    condition(256, 1000.0, n, reps, 412400)
    # sequential disjoint runs (robustness / known-answer)
    run_len = max(100, int(20000 * SCALE))
    keys, steps = sequential_trace(64, run_len)
    for name, fn in VARIANTS:
        c, w, ln = fn(64, keys, steps, name)
        print(f"sequential k=64 {name} comps={c:.3f} writes={w:.3f} "
              f"lines={ln:.3f}", flush=True)


if __name__ == "__main__":
    main()
