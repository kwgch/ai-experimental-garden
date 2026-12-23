#!/usr/bin/env python3
"""Independently reproduce the three-denomination greedy coin experiment."""

import math
import statistics


def coin_counts(a, b, limit=200):
    """Return (greedy, optimal) coin counts for amounts 1 through limit."""
    optimal = [0] * (limit + 1)
    counts = []
    for amount in range(1, limit + 1):
        optimal[amount] = 1 + min(
            optimal[amount - coin] for coin in (1, a, b) if coin <= amount
        )
        b_count, remainder = divmod(amount, b)
        a_count, ones = divmod(remainder, a)
        counts.append((b_count + a_count + ones, optimal[amount]))
    return counts


def average_ranks(values):
    """Assign one-based average ranks, including ties."""
    ranks = [0.0] * len(values)
    order = sorted(range(len(values)), key=values.__getitem__)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        rank = (start + 1 + end) / 2
        for index in order[start:end]:
            ranks[index] = rank
        start = end
    return ranks


def spearman(xs, ys):
    """Pearson correlation of average ranks."""
    rx, ry = average_ranks(xs), average_ranks(ys)
    mx, my = statistics.mean(rx), statistics.mean(ry)
    dx = [rank - mx for rank in rx]
    dy = [rank - my for rank in ry]
    denominator = math.sqrt(sum(x * x for x in dx) * sum(y * y for y in dy))
    return sum(x * y for x, y in zip(dx, dy)) / denominator


def calculate():
    rows = []
    maximum = -1
    maxima = []
    for a in range(2, 30):
        for b in range(a + 1, 31):
            counts = coin_counts(a, b)
            failures = sum(greedy > optimal for greedy, optimal in counts)
            s = a - b % a - b // a
            rows.append((a, b, s, b % a, failures))
            for amount, (greedy, optimal) in enumerate(counts, 1):
                excess = greedy - optimal
                if excess > maximum:
                    maximum = excess
                    maxima = []
                if excess == maximum:
                    maxima.append((a, b, amount))
    return rows, maximum, maxima


def main():
    rows, maximum, maxima = calculate()
    failed = [row for row in rows if row[4] > 0]
    print(f"systems: {len(rows)}")
    print(f"failed systems: {len(failed)}/{len(rows)} = {len(failed) / len(rows):.12f}")
    print(f"median failure rate, all: {statistics.median(row[4] for row in rows) / 200:.12f}")
    print(f"median failure rate, failed: {statistics.median(row[4] for row in failed) / 200:.12f}")
    print(f"maximum excess: {maximum}")
    print(f"maximum excess cases (a, b, amount): {maxima}")
    for label, subset in (
        ("all", rows),
        ("a odd", [row for row in rows if row[0] % 2]),
        ("a even", [row for row in rows if not row[0] % 2]),
    ):
        print(f"Spearman {label}: {spearman([row[2] for row in subset], [row[4] for row in subset]):.12f}")
    tp = sum(s > 0 and r > 0 and failures > 0 for _, _, s, r, failures in rows)
    fp = sum(s > 0 and r > 0 and failures == 0 for _, _, s, r, failures in rows)
    tn = sum(not (s > 0 and r > 0) and failures == 0 for _, _, s, r, failures in rows)
    fn = sum(not (s > 0 and r > 0) and failures > 0 for _, _, s, r, failures in rows)
    print(f"classifier TP={tp} FP={fp} TN={tn} FN={fn}")


if __name__ == "__main__":
    main()
