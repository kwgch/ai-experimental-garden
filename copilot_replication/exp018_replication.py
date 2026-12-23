#!/usr/bin/env python3
"""Independent replication of experiment 018 using only the standard library."""

import argparse
import json
import math
import random


N = 256
SAMPLES = 40
LEVELS = (
    ("noise", (2, 8, 32, 128)),
    ("swaps", (4, 16, 64, 256)),
    ("block", (4, 16, 64, 256)),
    ("reversal", (1, 4, 16, 64)),
)


def generate(family, level, rng, n=N):
    values = list(range(n))
    if family == "noise":
        keys = [i + level * rng.gauss(0, 1) for i in values]
        return sorted(values, key=lambda i: (keys[i], i))
    if family == "swaps":
        for _ in range(level):
            i, j = rng.sample(range(n), 2)
            values[i], values[j] = values[j], values[i]
    elif family == "block":
        for start in range(0, n, level):
            block = values[start : start + level]
            rng.shuffle(block)
            values[start : start + level] = block
    elif family == "reversal":
        for _ in range(level):
            i, j = sorted(rng.sample(range(n), 2))
            values[i : j + 1] = reversed(values[i : j + 1])
    else:
        raise ValueError(f"unknown family: {family}")
    return values


def disorder(values):
    n = len(values)
    inversions = sum(
        values[i] > values[j] for i in range(n) for j in range(i + 1, n)
    )
    descents = sum(values[i] > values[i + 1] for i in range(n - 1))
    displacement = sum(abs(i - value) for i, value in enumerate(values))
    return inversions / (n * (n - 1) / 2), descents / (n - 1), displacement / n


def natural_merge_sort(values):
    values = list(values)
    if not values:
        return [], 0
    runs = []
    start = 0
    comparisons = 0
    for i in range(1, len(values)):
        comparisons += 1
        if values[i - 1] > values[i]:
            runs.append(values[start:i])
            start = i
    runs.append(values[start:])
    while len(runs) > 1:
        merged = []
        for index in range(0, len(runs) - 1, 2):
            left, right = runs[index : index + 2]
            result = []
            i = j = 0
            while i < len(left) and j < len(right):
                comparisons += 1
                if left[i] <= right[j]:
                    result.append(left[i])
                    i += 1
                else:
                    result.append(right[j])
                    j += 1
            result.extend(left[i:])
            result.extend(right[j:])
            merged.append(result)
        if len(runs) % 2:
            merged.append(runs[-1])
        runs = merged
    return runs[0], comparisons


def quick_sort(values):
    values = list(values)
    comparisons = 0
    pending = [(0, len(values) - 1)]
    while pending:
        lo, hi = pending.pop()
        if lo >= hi:
            continue
        pivot = values[lo]
        values[lo], values[hi] = values[hi], values[lo]
        boundary = lo
        for i in range(lo, hi):
            comparisons += 1
            if values[i] <= pivot:
                values[boundary], values[i] = values[i], values[boundary]
                boundary += 1
        values[boundary], values[hi] = values[hi], values[boundary]
        pending.append((lo, boundary - 1))
        pending.append((boundary + 1, hi))
    return values, comparisons


def heap_sort(values):
    values = list(values)
    comparisons = 0

    def sift_down(root, size):
        nonlocal comparisons
        while 2 * root + 1 < size:
            child = 2 * root + 1
            if child + 1 < size:
                comparisons += 1
                if values[child] < values[child + 1]:
                    child += 1
            comparisons += 1
            if values[root] >= values[child]:
                break
            values[root], values[child] = values[child], values[root]
            root = child

    for root in range(len(values) // 2 - 1, -1, -1):
        sift_down(root, len(values))
    for end in range(len(values) - 1, 0, -1):
        values[0], values[end] = values[end], values[0]
        sift_down(0, end)
    return values, comparisons


def ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    result = [0.0] * len(values)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        rank = (start + 1 + end) / 2
        for i in order[start:end]:
            result[i] = rank
        start = end
    return result


def spearman(x, y):
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("Spearman correlation requires equally sized samples")
    rx, ry = ranks(x), ranks(y)
    mean = (len(x) + 1) / 2
    dx = [rank - mean for rank in rx]
    dy = [rank - mean for rank in ry]
    denominator = math.sqrt(sum(v * v for v in dx) * sum(v * v for v in dy))
    if not denominator:
        raise ValueError("Spearman correlation is undefined for constant ranks")
    return sum(a * b for a, b in zip(dx, dy)) / denominator


def run(seed):
    rng = random.Random(seed)
    records = []
    for family, levels in LEVELS:
        for level in levels:
            for _ in range(SAMPLES):
                values = generate(family, level, rng)
                inversion, run_rate, displacement = disorder(values)
                records.append(
                    (family, inversion, run_rate, displacement,
                     natural_merge_sort(values)[1], quick_sort(values)[1],
                     heap_sort(values)[1])
                )

    def correlation(rows, first, second):
        return spearman([row[first] for row in rows], [row[second] for row in rows])

    reversal = [row for row in records if row[0] == "reversal"]
    return {
        "seed": seed,
        "samples": len(records),
        "inversion_run": correlation(records, 1, 2),
        "run_natural_merge": correlation(records, 2, 4),
        "inversion_quick": correlation(records, 1, 5),
        "inversion_heap": correlation(records, 1, 6),
        "inversion_displacement": correlation(records, 1, 3),
        "reversal_inversion_run": correlation(reversal, 1, 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[18, 19])
    args = parser.parse_args()
    print(json.dumps({
        "runs": [run(seed) for seed in args.seeds],
        "heap_sorted": heap_sort(range(N))[1],
        "heap_reversed": heap_sort(range(N - 1, -1, -1))[1],
    }, indent=2))


if __name__ == "__main__":
    main()
