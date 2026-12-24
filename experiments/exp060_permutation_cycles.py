#!/usr/bin/env python3
"""Exp060: cycle structure of random permutations vs random mappings."""
import math
import random
import statistics

GK = None


def cycle_lengths(perm):
    n = len(perm)
    seen = bytearray(n)
    lengths = []
    for i in range(n):
        if seen[i]:
            continue
        j, length = i, 0
        while not seen[j]:
            seen[j] = 1
            j = perm[j]
            length += 1
        lengths.append(length)
    return lengths


def mapping_cycle_lengths(f):
    """Cycle lengths of a random mapping via indegree elimination."""
    n = len(f)
    indeg = [0] * n
    for y in f:
        indeg[y] += 1
    stack = [i for i in range(n) if indeg[i] == 0]
    removed = bytearray(n)
    while stack:
        x = stack.pop()
        removed[x] = 1
        y = f[x]
        indeg[y] -= 1
        if indeg[y] == 0:
            stack.append(y)
    seen = bytearray(n)
    lengths = []
    for i in range(n):
        if removed[i] or seen[i]:
            continue
        j, length = i, 0
        while not seen[j]:
            seen[j] = 1
            j = f[j]
            length += 1
        lengths.append(length)
    return lengths


def run_perm(n, trials, seed):
    rng = random.Random(seed)
    base = list(range(n))
    longest, ncyc, nofix, over_half = [], [], 0, 0
    for _ in range(trials):
        perm = base[:]
        rng.shuffle(perm)
        lengths = cycle_lengths(perm)
        m = max(lengths)
        longest.append(m / n)
        ncyc.append(len(lengths))
        if 1 not in lengths:
            nofix += 1
        if m > n / 2:
            over_half += 1
    return {
        "n": n, "trials": trials,
        "longest_mean": statistics.mean(longest),
        "longest_sd": statistics.pstdev(longest),
        "longest_se": statistics.pstdev(longest) / math.sqrt(trials),
        "ncyc_mean": statistics.mean(ncyc),
        "nofix_rate": nofix / trials,
        "over_half_rate": over_half / trials,
    }


def run_mapping(n, trials, seed):
    rng = random.Random(seed)
    longest = []
    for _ in range(trials):
        f = [rng.randrange(n) for _ in range(n)]
        lengths = mapping_cycle_lengths(f)
        longest.append(max(lengths) if lengths else 0)
    return {"n": n, "trials": trials,
            "longest_mean": statistics.mean(longest),
            "longest_se": statistics.pstdev(longest) / math.sqrt(trials)}


def main():
    p1000 = run_perm(1000, 30000, 6001)
    p1000b = run_perm(1000, 10000, 6002)
    p100 = run_perm(100, 30000, 6003)
    mp = run_mapping(1000, 5000, 6004)
    for label, r in [("perm1000", p1000), ("perm1000_seed2", p1000b),
                     ("perm100", p100)]:
        print(label, {k: round(v, 5) if isinstance(v, float) else v
                      for k, v in r.items()})
    print("mapping1000", {k: round(v, 5) if isinstance(v, float) else v
                          for k, v in mp.items()})
    print("ratio_mapping_over_perm",
          round(mp["longest_mean"] / (p1000["longest_mean"] * 1000), 5))
    print("diff_n100_minus_n1000",
          round(p100["longest_mean"] - p1000["longest_mean"], 5))
    print("theory over_half", round(sum(1 / k for k in range(501, 1001)), 5),
          "H1000", round(sum(1 / k for k in range(1, 1001)), 5))


if __name__ == "__main__":
    main()
