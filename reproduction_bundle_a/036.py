#!/usr/bin/env python3
"""Independent branching-process reproduction; print Markdown results."""

import math
import random
from decimal import Decimal, getcontext


DISTRIBUTIONS = {
    "m=1.2 A": ["0.4", "0", "0.6"],
    "m=1.2 B": ["0.2", "0.6", "0", "0.2"],
    "m=1.2 C": ["0.1", "0.8", "0", "0", "0.1"],
    "m=1.05 A": ["0.475", "0", "0.525"],
    "m=1.05 B": ["0.3", "0.525", "0", "0.175"],
    "m=1.05 C": ["0.2125", "0.7", "0", "0", "0.0875"],
}


def exact(values):
    p = list(map(Decimal, values))
    mean = sum(i * v for i, v in enumerate(p))
    variance = sum(i * i * v for i, v in enumerate(p)) - mean * mean
    q = Decimal(0)
    while True:
        following = p[0] + sum(v * q ** i for i, v in enumerate(p[1:], 1))
        if abs(following - q) < Decimal("1e-15"):
            return mean, variance, p[0], following
        q = following


def simulate(values, seed, trials=20000):
    rng = random.Random(seed)
    cumulative = []
    total = 0.0
    for p in values:
        total += float(p)
        cumulative.append(total)
    extinct = 0
    for _ in range(trials):
        population = 1
        for _ in range(200):
            next_population = 0
            for _ in range(population):
                u = rng.random()
                next_population += next(i for i, bound in enumerate(cumulative)
                                       if u < bound or i == len(cumulative) - 1)
                if next_population > 500:
                    break
            population = next_population
            if population == 0:
                extinct += 1
                break
            if population > 500:
                break
    p = extinct / trials
    return p, math.sqrt(p * (1 - p) / trials)


def main():
    getcontext().prec = 50
    print("## Experiment 036: branching-process extinction\n")
    print("Python standard library; Decimal precision 50. PGF iteration begins at zero and stops when the absolute change is below 1e-15; reported q is the new iterate. Moments use exact decimal arithmetic.")
    print("\n| Distribution | Mean | Variance | P(0) | q |")
    print("|---|---:|---:|---:|---:|")
    for name, values in DISTRIBUTIONS.items():
        mean, var, zero, q = exact(values)
        print(f"| {name} | {mean} | {var} | {zero} | {q:.12f} |")
    print("\nSimulation: Python `random.Random` (MT19937), one uniform per individual in generation order; cumulative-probability inverse CDF (a boundary goes to the next interval). Stop immediately when the next generation exceeds 500, at extinction, or after 200 generations. Each distribution has 20,000 trials; fresh seed shown below. The SE is sqrt(p(1-p)/n), also the SE of the difference from deterministic q.")
    print("\n| Distribution | Seed | Extinction | SE | simulated − q |")
    print("|---|---:|---:|---:|---:|")
    for seed, (name, values) in enumerate(list(DISTRIBUTIONS.items())[:3], 3601):
        p, se = simulate(values, seed)
        print(f"| {name} | {seed} | {p:.6f} | {se:.6f} | {p-float(exact(values)[3]):+.6f} |")


if __name__ == "__main__":
    main()
