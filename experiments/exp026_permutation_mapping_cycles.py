#!/usr/bin/env python3
"""Experiment 026: cycle structure of permutations vs random mappings.

Permutation: largest cycle is a constant fraction of n (Golomb-Dickman
~0.624), cycle count mean H_n, P(largest > n/2) = sum_{k>n/2} 1/k ~ ln2.
Random mapping: cyclic points are O(sqrt n) (mean sqrt(pi n/2)), and
conditional on the cyclic set the restriction is a uniform permutation,
so cycle count mean is E[H_C] ~ (1/2) ln n + 0.635 and the largest
cycle is O(sqrt n). Robustness: n=500 vs n=2000 scaling check.
"""
import math
import random


def perm_cycle_stats(p):
    n = len(p)
    seen = bytearray(n)
    cycles = 0
    largest = 0
    for i in range(n):
        if not seen[i]:
            cycles += 1
            length = 0
            j = i
            while not seen[j]:
                seen[j] = 1
                j = p[j]
                length += 1
            if length > largest:
                largest = length
    return cycles, largest


def mapping_cycle_stats(f):
    n = len(f)
    indeg = [0] * n
    for x in f:
        indeg[x] += 1
    stack = [i for i in range(n) if indeg[i] == 0]
    removed = bytearray(n)
    while stack:
        u = stack.pop()
        removed[u] = 1
        v = f[u]
        indeg[v] -= 1
        if indeg[v] == 0:
            stack.append(v)
    cyclic = n - sum(removed)
    seen = bytearray(n)
    cycles = 0
    largest = 0
    for i in range(n):
        if not removed[i] and not seen[i]:
            cycles += 1
            length = 0
            j = i
            while not seen[j]:
                seen[j] = 1
                j = f[j]
                length += 1
            if length > largest:
                largest = length
    return cycles, largest, cyclic


def _summarize(rows, keys):
    out = {}
    m = len(rows)
    for k in keys:
        vals = [r[k] for r in rows]
        mean = sum(vals) / m
        var = sum((v - mean) ** 2 for v in vals) / m
        half = m // 2
        out[k] = {
            "mean": mean,
            "sd": math.sqrt(var),
            "se": math.sqrt(var / m),
            "split_half_diff": abs(sum(vals[:half]) / half
                                   - sum(vals[half:]) / (m - half)),
        }
    return out


def run(n=2000, trials=12000, seed=42):
    rng = random.Random(seed)
    perm_rows = []
    base = list(range(n))
    for _ in range(trials):
        p = base[:]
        rng.shuffle(p)
        cycles, largest = perm_cycle_stats(p)
        perm_rows.append({
            "cycles": cycles,
            "largest_frac": largest / n,
            "largest_gt_half": 1.0 if largest > n / 2 else 0.0,
        })
    map_rows = []
    root_n = math.sqrt(n)
    for _ in range(trials):
        f = [rng.randrange(n) for _ in range(n)]
        cycles, largest, cyclic = mapping_cycle_stats(f)
        map_rows.append({
            "cycles": cycles,
            "cyclic_over_rootn": cyclic / root_n,
            "largest_over_rootn": largest / root_n,
            "largest_frac": largest / n,
        })
    return {
        "perm": _summarize(perm_rows,
                           ("cycles", "largest_frac", "largest_gt_half")),
        "mapping": _summarize(map_rows,
                              ("cycles", "cyclic_over_rootn",
                               "largest_over_rootn", "largest_frac")),
    }


def main():
    for n, trials in ((2000, 12000), (500, 12000)):
        r = run(n=n, trials=trials, seed=42)
        print(f"n={n} trials={trials}")
        for kind in ("perm", "mapping"):
            for k, v in r[kind].items():
                print(f"  {kind} {k}: mean {v['mean']:.4f} sd {v['sd']:.4f} "
                      f"se {v['se']:.4f} splitdiff {v['split_half_diff']:.4f}")
    print("anchors: H_2000", sum(1.0 / k for k in range(1, 2001)),
          "sum_{k>1000}1/k", sum(1.0 / k for k in range(1001, 2001)),
          "sqrt(pi/2)", math.sqrt(math.pi / 2))


if __name__ == "__main__":
    main()
