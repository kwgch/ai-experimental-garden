#!/usr/bin/env python3
"""Independent replication of experiment 021."""

import math
import random


N = 300_000
SEEDS = (21001, 21002)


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


def correlation(xs, ys):
    n = len(xs)
    mean_x = math.fsum(xs) / n
    mean_y = math.fsum(ys) / n
    xx = math.fsum((x - mean_x) ** 2 for x in xs)
    yy = math.fsum((y - mean_y) ** 2 for y in ys)
    xy = math.fsum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    return xy / math.sqrt(xx * yy)


def select(pairs, criterion, fraction):
    count = round(len(pairs) * fraction)
    return sorted(pairs, key=criterion, reverse=True)[:count]


def sample(rng, distribution):
    if distribution == "normal":
        return rng.gauss(0, 1)
    if distribution == "uniform":
        return rng.random()
    if distribution == "exponential":
        return rng.expovariate(1)
    if distribution == "lognormal":
        return math.exp(rng.gauss(0, 1))
    if distribution == "pareto":
        return rng.paretovariate(1.5)
    raise ValueError(distribution)


def run(distribution, seed, n=N):
    rng = random.Random(seed)
    pairs = [(sample(rng, distribution), sample(rng, distribution)) for _ in range(n)]
    selections = (
        ("sum 50%", lambda pair: pair[0] + pair[1], 0.5),
        ("sum 10%", lambda pair: pair[0] + pair[1], 0.1),
        ("sum 1%", lambda pair: pair[0] + pair[1], 0.01),
        ("max 10%", max, 0.1),
        ("X 10%", lambda pair: pair[0], 0.1),
    )
    results = []
    for label, criterion, fraction in selections:
        chosen = select(pairs, criterion, fraction)
        xs, ys = zip(*chosen)
        results.append((label, correlation(ranks(xs), ranks(ys)), correlation(xs, ys)))
    return results


def main():
    print("| Distribution | Selection | Spearman seed 21001 | seed 21002 | difference | SE | Pearson seed 21001 | seed 21002 | difference | SE |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for distribution in ("normal", "uniform", "exponential", "lognormal", "pareto"):
        first, second = (run(distribution, seed) for seed in SEEDS)
        for (label, s1, p1), (_, s2, p2) in zip(first, second):
            print(f"| {distribution} | {label} | {s1:.6f} | {s2:.6f} | {s2-s1:+.6f} | {abs(s2-s1)/2:.6f} | {p1:.6f} | {p2:.6f} | {p2-p1:+.6f} | {abs(p2-p1)/2:.6f} |")


if __name__ == "__main__":
    main()
