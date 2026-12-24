#!/usr/bin/env python3
"""Experiment 064: exact distribution iteration for the Ehrenfest urn.

The transition kernel is applied to every state in binary64 arithmetic;
there is no simulation or approximation of the distribution's support.
Stationary probabilities come from exact integer binomial coefficients.
Closed-form first and second moments independently check the iteration.
"""

import math


CASES = (
    (100, True, (58, 115, 172, 230, 345, 460)),
    (100, False, (115, 230, 460)),
    (400, True, (599, 1198, 2396)),
)


def moments(distribution):
    mean = math.fsum(k * probability for k, probability in enumerate(distribution))
    variance = math.fsum(
        (k - mean) ** 2 * probability
        for k, probability in enumerate(distribution)
    )
    return mean, variance


def expected_moments(n, lazy, t):
    move_probability = 0.5 if lazy else 1.0
    first_mode = (1 - 2 * move_probability / n) ** t
    second_mode = (1 - 4 * move_probability / n) ** t
    mean = n * (1 - first_mode) / 2
    factorial_second = n * (n - 1) * (1 - 2 * first_mode + second_mode) / 4
    return mean, factorial_second + mean - mean * mean


def run_case(n, lazy, checkpoints):
    stationary = [math.comb(n, k) / (1 << n) for k in range(n + 1)]
    distribution = [1.0] + [0.0] * n
    move_probability = 0.5 if lazy else 1.0
    checkpoints = set(checkpoints)

    for t in range(1, max(checkpoints) + 1):
        next_distribution = [0.0] * (n + 1)
        for k, probability in enumerate(distribution):
            if lazy:
                next_distribution[k] += probability * 0.5
            if k < n:
                next_distribution[k + 1] += probability * move_probability * (n - k) / n
            if k > 0:
                next_distribution[k - 1] += probability * move_probability * k / n
        distribution = next_distribution

        if t in checkpoints:
            mean, variance = moments(distribution)
            expected_mean, expected_variance = expected_moments(n, lazy, t)
            assert abs(math.fsum(distribution) - 1) < 1e-12
            assert abs(mean - expected_mean) < 1e-9
            assert abs(variance - expected_variance) < 1e-8
            if not lazy:
                assert all(distribution[k] == 0 for k in range(n + 1) if k % 2 != t % 2)
            tv = math.fsum(abs(p - q) for p, q in zip(distribution, stationary)) / 2
            print(f"{n:3d}  {'lazy' if lazy else 'nonlazy':7s}  {t:4d}  "
                  f"{tv:.8f}  {mean:.8f}  {variance:.8f}  {variance / (n / 4):.8f}")


def main():
    print("Experiment 064: Ehrenfest urn, X_0 = 0")
    print("n    kernel      t  TV          mean          variance      variance/(n/4)")
    for case in CASES:
        run_case(*case)
    print()
    print("Method: iterate the full finite-state distribution in binary64; compute")
    print("stationary Binomial(n, 1/2) probabilities from integer coefficients.")
    print("Summations use math.fsum; mass and closed-form moments are checked.")
    print("TV is half the sum of absolute differences from stationarity.")
    print("The nonlazy chain alternates parity, so its TV distance is at least")
    print("1/2 even when its mean and variance approach stationary values.")
    print("Variance/(n/4) compares spread with the stationary variance; it")
    print("alone does not measure convergence of the full distribution.")


if __name__ == "__main__":
    main()
