#!/usr/bin/env python3
"""Experiment 030 (follow-up, Uncertainty 35): largest connected
component of a random mapping vs its largest cycle. Component sizes
are predicted to concentrate (PD(1/2)-like, largest mean ~0.758n)
while the largest cycle is O(sqrt n) (exp026: 0.786 sqrt n), so the
ratio is in the tens. Alternative mechanism: trees attach in
proportion to cyclic points, putting the largest component near the
largest cycle's share of cyclic points (~0.624).
"""
import math
import random


def component_and_cycle(f):
    n = len(f)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in enumerate(f):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj
    sizes = {}
    for i in range(n):
        r = find(i)
        sizes[r] = sizes.get(r, 0) + 1
    largest_comp = max(sizes.values())
    # Largest directed cycle via indegree elimination.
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
    seen = bytearray(n)
    largest_cycle = 0
    for i in range(n):
        if not removed[i] and not seen[i]:
            length, j = 0, i
            while not seen[j]:
                seen[j] = 1
                j = f[j]
                length += 1
            largest_cycle = max(largest_cycle, length)
    return largest_comp, largest_cycle


def run(n=2000, trials=8000, seed=42):
    rng = random.Random(seed)
    fracs, ratios, cycles = [], [], []
    for _ in range(trials):
        f = [rng.randrange(n) for _ in range(n)]
        comp, cycle = component_and_cycle(f)
        fracs.append(comp / n)
        ratios.append(comp / cycle)
        cycles.append(cycle / math.sqrt(n))
    fracs_sorted = sorted(fracs)
    m = sum(fracs) / trials
    sd = math.sqrt(sum((x - m) ** 2 for x in fracs) / trials)
    return {
        "comp_frac_mean": m,
        "comp_frac_sd": sd,
        "comp_frac_se": sd / math.sqrt(trials),
        "comp_frac_median": fracs_sorted[trials // 2],
        "p_gt_half": sum(1 for x in fracs if x > 0.5) / trials,
        "ratio_mean": sum(ratios) / trials,
        "ratio_median": sorted(ratios)[trials // 2],
        "cycle_over_rootn_mean": sum(cycles) / trials,
    }


def main():
    results = {}
    for n in (2000, 500):
        r = run(n=n, seed=42)
        results[n] = r
        print(f"n={n}")
        for k, v in r.items():
            print(f"  {k}: {v:.5f}")
    print("diff n500-n2000 comp_frac_mean:",
          f"{results[500]['comp_frac_mean'] - results[2000]['comp_frac_mean']:.5f}")


if __name__ == "__main__":
    main()
