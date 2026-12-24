#!/usr/bin/env python3
"""Independent replication of experiment 023."""

import math


P = 0.6


def binomial_probabilities(n, p):
    logs = [
        math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
        + k * math.log(p) + (n - k) * math.log1p(-p)
        for k in range(n + 1)
    ]
    weights = [math.exp(value - max(logs)) for value in logs]
    total = math.fsum(weights)
    return [weight / total for weight in weights]


def fraction(k, m):
    return min(0.95, max(0.0, 2 * k / m - 1))


def growth(f):
    return P * math.log1p(f) + (1 - P) * math.log1p(-f)


def expected_growth(m, probabilities, shrinkage):
    return math.fsum(prob * growth(shrinkage * fraction(k, m))
                     for k, prob in enumerate(probabilities))


def loss_probability(f, path_probabilities):
    if f == 0:
        return 0.0
    win = math.log1p(f)
    loss = math.log1p(-f)
    n = len(path_probabilities) - 1
    return math.fsum(prob for w, prob in enumerate(path_probabilities)
                     if w * win + (n - w) * loss < 0)


def run(m, path_probabilities):
    probabilities = binomial_probabilities(m, P)
    grid = [(expected_growth(m, probabilities, i / 100), i / 100)
            for i in range(101)]
    best_growth, best_lambda = max(grid)
    negative = math.fsum(prob for k, prob in enumerate(probabilities)
                         if growth(fraction(k, m)) < 0)
    losses = [
        math.fsum(prob * loss_probability(shrinkage * fraction(k, m), path_probabilities)
                  for k, prob in enumerate(probabilities))
        for shrinkage in (1, 0.5)
    ]
    return (expected_growth(m, probabilities, 1),
            expected_growth(m, probabilities, 0.5),
            best_lambda, best_growth, negative, *losses)


def main():
    paths = binomial_probabilities(1000, P)
    print(f"Oracle g(0.2): {growth(0.2):.12f}")
    print("| m | E[g], λ=1 | E[g], λ=0.5 | Best λ | Best E[g] | P(g<0) | P(loss), λ=1 | P(loss), λ=0.5 |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m in (20, 100):
        g1, ghalf, best, gb, negative, loss1, losshalf = run(m, paths)
        print(f"| {m} | {g1:.12f} | {ghalf:.12f} | {best:.2f} | {gb:.12f} | {negative:.12f} | {loss1:.12f} | {losshalf:.12f} |")


if __name__ == "__main__":
    main()
