#!/usr/bin/env python3
"""Independent replication of experiment 009; Python standard library only."""

import math
import random


N = 8
SIZE = 1 << N
BIAS_LEVELS = (0.1, 0.3, 0.5, 0.7, 0.9)
SAMPLES_PER_BIAS = 400
SEED = 20261227
RHO = 0.9


def lz78_phrases(bits):
    """Count LZ78 phrases, including a nonempty trailing dictionary match."""
    dictionary = set()
    phrase = ""
    count = 0
    for bit in bits:
        phrase += str(bit)
        if phrase not in dictionary:
            dictionary.add(phrase)
            count += 1
            phrase = ""
    return count + bool(phrase)


def total_influence(bits):
    return sum(
        bits[x] != bits[x ^ (1 << i)]
        for x in range(SIZE)
        for i in range(N)
    ) / SIZE


def fourier_metrics(bits, rho=RHO):
    coefficients = [1 - 2 * bit for bit in bits]
    stride = 1
    while stride < SIZE:
        for start in range(0, SIZE, 2 * stride):
            for offset in range(stride):
                a = coefficients[start + offset]
                b = coefficients[start + offset + stride]
                coefficients[start + offset] = a + b
                coefficients[start + offset + stride] = a - b
        stride *= 2
    weights = [(coefficient / SIZE) ** 2 for coefficient in coefficients]
    low_degree = math.fsum(
        weight for mask, weight in enumerate(weights) if mask.bit_count() <= 1
    )
    stability = math.fsum(
        weight * rho ** mask.bit_count() for mask, weight in enumerate(weights)
    )
    return low_degree, stability


def metrics(bits):
    low_degree, stability = fourier_metrics(bits)
    return lz78_phrases(bits), total_influence(bits), low_degree, stability


def average_ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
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
    if len(xs) != len(ys) or len(xs) < 2:
        raise ValueError("Spearman correlation requires equally sized samples of size >= 2")
    rx, ry = average_ranks(xs), average_ranks(ys)
    mean = (len(xs) + 1) / 2
    dx = [rank - mean for rank in rx]
    dy = [rank - mean for rank in ry]
    denominator = math.sqrt(math.fsum(x * x for x in dx) * math.fsum(y * y for y in dy))
    if denominator == 0:
        raise ValueError("Spearman correlation is undefined for constant ranks")
    return math.fsum(x * y for x, y in zip(dx, dy)) / denominator


def main():
    rng = random.Random(SEED)
    groups = {}
    for p in BIAS_LEVELS:
        groups[p] = [
            metrics([int(rng.random() < p) for _ in range(SIZE)])
            for _ in range(SAMPLES_PER_BIAS)
        ]

    all_samples = [sample for group in groups.values() for sample in group]
    print("| 母集団 | 件数 | LZ78句数と平均感度のSpearman相関 |")
    print("|---|---:|---:|")
    for label, samples in [
        ("全体", all_samples),
        ("p=0.5", groups[0.5]),
        ("p=0.1", groups[0.1]),
        ("p=0.3", groups[0.3]),
    ]:
        correlation = spearman([row[0] for row in samples], [row[1] for row in samples])
        print(f"| {label} | {len(samples)} | {correlation:.6f} |")

    print("\n| p | 平均LZ78句数 | 平均感度の平均 | 平均 W≤1 | 平均ノイズ安定性 |")
    print("|---:|---:|---:|---:|---:|")
    for p, samples in groups.items():
        means = [math.fsum(row[i] for row in samples) / len(samples) for i in range(4)]
        print(f"| {p:.1f} | " + " | ".join(f"{value:.6f}" for value in means) + " |")

    functions = [
        ("パリティ", lambda x: x.bit_count() % 2),
        ("多数決", lambda x: int(x.bit_count() > N // 2)),
        ("AND", lambda x: int(x == SIZE - 1)),
        ("OR", lambda x: int(x != 0)),
        ("独裁者", lambda x: x & 1),
    ]
    print("\n| 関数 | LZ78句数 | 平均感度 |")
    print("|---|---:|---:|")
    for name, function in functions:
        bits = [function(x) for x in range(SIZE)]
        print(f"| {name} | {lz78_phrases(bits)} | {total_influence(bits):.6f} |")


if __name__ == "__main__":
    main()
