#!/usr/bin/env python3
"""Independent replication of experiment 022."""

import math
import random


WARMUP = 20_000
N = 400_000
SEEDS = (22001, 22002)
CONDITIONS = (
    ("MM", "exp", "exp"),
    ("MD", "exp", "det"),
    ("DM", "det", "exp"),
    ("ML2", "exp", "lognorm2"),
    ("DL2", "det", "lognorm2"),
    ("B2D", "lognorm2", "det"),
    ("B2M", "lognorm2", "exp"),
)


def sample(rng, distribution, mean):
    if distribution == "exp":
        return rng.expovariate(1 / mean)
    if distribution == "det":
        return mean
    if distribution == "lognorm2":
        sigma = math.sqrt(math.log(5))
        return rng.lognormvariate(math.log(mean) - sigma * sigma / 2, sigma)
    raise ValueError(distribution)


def simulate(arrival, service, seed, n=N, warmup=WARMUP):
    rng = random.Random(seed)
    wait = 0.0
    waits = []
    for i in range(warmup + n):
        a = sample(rng, arrival, 1.25)
        s = sample(rng, service, 1.0)
        if i >= warmup:
            waits.append(wait)
        wait = max(0.0, wait + s - a)
    waits.sort()
    return math.fsum(waits) / n, waits[math.ceil(0.95 * n) - 1]


def main():
    print("| Condition | Mean seed 22001 | seed 22002 | difference | SE | p95 seed 22001 | seed 22002 | difference | SE |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for label, arrival, service in CONDITIONS:
        (m1, p1), (m2, p2) = (simulate(arrival, service, seed) for seed in SEEDS)
        print(f"| {label} | {m1:.6f} | {m2:.6f} | {m2-m1:+.6f} | {abs(m2-m1)/2:.6f} | {p1:.6f} | {p2:.6f} | {p2-p1:+.6f} | {abs(p2-p1)/2:.6f} |")


if __name__ == "__main__":
    main()
