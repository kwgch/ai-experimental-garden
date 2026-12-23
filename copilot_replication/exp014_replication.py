#!/usr/bin/env python3
"""Independent, deterministic replication of the Collatz rank statistics."""

import math
import statistics
from fractions import Fraction


def collatz_records(limit):
    """Return (start, steps to 1, peak including start) for 1..limit."""
    cache = {1: (0, 1)}
    records = []
    for start in range(1, limit + 1):
        path = []
        value = start
        while value not in cache:
            path.append(value)
            value = value // 2 if value % 2 == 0 else 3 * value + 1
        steps, peak = cache[value]
        for value in reversed(path):
            steps += 1
            peak = max(value, peak)
            cache[value] = (steps, peak)
        steps, peak = cache[start]
        records.append((start, steps, peak))
    return records


def ranks_doubled(values):
    """Return twice the average ranks, using one-based ranks for ties."""
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0] * len(values)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        for index in order[i:j]:
            ranks[index] = i + 1 + j
        i = j
    return ranks


def spearman(left, right):
    if len(left) != len(right) or not left:
        raise ValueError("inputs must have the same nonzero length")
    x = ranks_doubled(left)
    y = ranks_doubled(right)
    n = len(x)
    numerator = n * sum(a * b for a, b in zip(x, y)) - sum(x) * sum(y)
    x_variance = n * sum(a * a for a in x) - sum(x) ** 2
    y_variance = n * sum(b * b for b in y) - sum(y) ** 2
    if not x_variance or not y_variance:
        raise ValueError("Spearman correlation is undefined for constant ranks")
    return numerator / math.sqrt(x_variance * y_variance)


def peak_ratio(record):
    start, _, peak = record
    return Fraction(peak, start)


def top_starts(records, key, count):
    """Select exactly count records, breaking ties by ascending start."""
    return {record[0] for record in sorted(records, key=lambda r: (-key(r), r[0]))[:count]}


def report(records):
    starts = [record[0] for record in records]
    steps = [record[1] for record in records]
    ratios = [peak_ratio(record) for record in records]
    upper = [record for record in records if 10001 <= record[0] <= 20000]
    lower = [record for record in records if record[0] <= 5000]
    count = len(records) // 10
    step_top = top_starts(records, lambda r: r[1], count)
    ratio_top = top_starts(records, peak_ratio, count)
    overlap = len(step_top & ratio_top)
    over_ten = sum(peak > 10 * start for start, _, peak in records)

    print(f"n=1..{len(records)}")
    print(f"Spearman(steps, log2(peak/n)): {spearman(steps, ratios):.12f}")
    print("Spearman(steps, log2(peak/n)), n=10001..20000: "
          f"{spearman([r[1] for r in upper], [peak_ratio(r) for r in upper]):.12f}")
    print(f"Spearman(n, steps): {spearman(starts, steps):.12f}")
    print(f"Spearman(n, log2(peak/n)): {spearman(starts, ratios):.12f}")
    print(f"Median steps: {statistics.median(steps):g}")
    print(f"Top 10% overlap: {overlap}/{count} = {overlap / count:.12f}")
    print(f"Peak > 10n: {over_ten}/{len(records)} = {over_ten / len(records):.12f}")
    print("Spearman(steps, log2(peak/n)), n=1..5000: "
          f"{spearman([r[1] for r in lower], [peak_ratio(r) for r in lower]):.12f}")


if __name__ == "__main__":
    report(collatz_records(20000))
