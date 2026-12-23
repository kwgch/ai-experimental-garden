#!/usr/bin/env python3
"""Independently reproduce the four-denomination pairwise classifier."""

from itertools import combinations
from math import sqrt
from statistics import median


LIMIT = 200


def coin_counts(coins, limit=LIMIT):
    optimal = [0] + [limit + 1] * limit
    greedy = [0] * (limit + 1)
    for amount in range(1, limit + 1):
        optimal[amount] = 1 + min(
            optimal[amount - coin] for coin in coins if coin <= amount
        )
        remainder = amount
        for coin in reversed(coins):
            count, remainder = divmod(remainder, coin)
            greedy[amount] += count
    return greedy, optimal


def pair_score(x, y):
    quotient, remainder = divmod(y, x)
    return x - remainder - quotient, remainder


def ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    result = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        rank = (start + 1 + end) / 2
        for index in order[start:end]:
            result[index] = rank
        start = end
    return result


def spearman(xs, ys):
    x_ranks, y_ranks = ranks(xs), ranks(ys)
    x_mean = sum(x_ranks) / len(x_ranks)
    y_mean = sum(y_ranks) / len(y_ranks)
    dx = [rank - x_mean for rank in x_ranks]
    dy = [rank - y_mean for rank in y_ranks]
    denominator = sqrt(sum(x * x for x in dx) * sum(y * y for y in dy))
    return sum(x * y for x, y in zip(dx, dy)) / denominator if denominator else None


def experiment():
    rows = []
    for denominations in combinations(range(2, 31), 3):
        greedy, optimal = coin_counts((1,) + denominations)
        excess = [g - o for g, o in zip(greedy[1:], optimal[1:])]
        scores = [pair_score(x, y) for x, y in combinations(denominations, 2)]
        adjacent = [pair_score(x, y) for x, y in zip(denominations, denominations[1:])]
        rows.append((
            sum(value > 0 for value in excess),
            max(excess),
            max(score for score, _ in scores),
            any(score > 0 and remainder > 0 for score, remainder in scores),
            any(score > 0 and remainder > 0 for score, remainder in adjacent),
        ))
    return rows


def main():
    rows = experiment()
    failed = [row for row in rows if row[0] > 0]
    false_negatives = sum(count > 0 and not predicted for count, _, _, predicted, _ in rows)
    false_positives = sum(count == 0 and predicted for count, _, _, predicted, _ in rows)
    adjacent_matches = sum((count > 0) == predicted for count, _, _, _, predicted in rows)
    all_correlation = spearman([row[2] for row in rows], [row[0] for row in rows])
    failed_correlation = spearman([row[2] for row in failed], [row[0] for row in failed])
    print(f"systems: {len(rows)}")
    print(f"failed systems: {len(failed)}/{len(rows)} = {len(failed) / len(rows):.12f}")
    print(f"pairwise accuracy: {len(rows) - false_negatives - false_positives}/{len(rows)}"
          f" = {(len(rows) - false_negatives - false_positives) / len(rows):.12f}")
    print(f"pairwise false negatives: {false_negatives}")
    print(f"pairwise false positives: {false_positives}")
    print(f"adjacent accuracy: {adjacent_matches}/{len(rows)} = {adjacent_matches / len(rows):.12f}")
    print(f"median failure amount rate among failed systems: {median(row[0] for row in failed) / LIMIT:.12f}")
    print(f"maximum excess coins: {max(row[1] for row in rows)}")
    print(f"Spearman(max s, failure amount rate), all systems: {all_correlation:.12f}")
    print(f"Spearman(max s, failure amount rate), failed systems: {failed_correlation:.12f}")


if __name__ == "__main__":
    main()
