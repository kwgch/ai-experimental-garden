#!/usr/bin/env python3
"""Independent replication of experiment 020, using exact public odds."""

from fractions import Fraction
from functools import lru_cache
import random


CLASSIC = ((100, 60),)
MIXED = ((90, 60), (10, 90))
SEEDS = (2026, 2027)
TRIALS = 8000
AGENTS = 200


def decisions(odds, accuracy):
    """Actions for signals 0 and 1, respectively, including tie-breaking."""
    n, d = odds.numerator, odds.denominator
    return (
        int(n * (100 - accuracy) > d * accuracy),
        int(n * accuracy >= d * (100 - accuracy)),
    )


@lru_cache(maxsize=None)
def public_update(odds, types):
    """Return each type's decisions and the public odds after each action."""
    rules = tuple(decisions(odds, accuracy) for _, accuracy in types)
    # Probabilities of action 1 conditional on state 0 and 1, scaled by 10000.
    p0 = p1 = 0
    for (weight, accuracy), (a0, a1) in zip(types, rules):
        p0 += weight * (a0 * accuracy + a1 * (100 - accuracy))
        p1 += weight * (a0 * (100 - accuracy) + a1 * accuracy)
    after0 = odds * Fraction(10000 - p1, 10000 - p0) if p0 < 10000 else None
    after1 = odds * Fraction(p1, p0) if p0 > 0 else None
    return rules, (after0, after1)


def simulate(types, seed, trials=TRIALS, agents=AGENTS):
    rng = random.Random(seed)
    correct = dependent = pairs = recovered = 0
    for _ in range(trials):
        state = int(rng.random() < 0.5)
        odds = Fraction(1)
        previous_wrong = False
        had_pair = False
        for _ in range(agents):
            if types == MIXED:
                type_index = int(rng.random() >= 0.9)
            else:
                type_index = 0
            accuracy = types[type_index][1]
            signal = state if rng.random() < accuracy / 100 else 1 - state
            rules, next_odds = public_update(odds, types)
            a0, a1 = rules[type_index]
            dependent += a0 != a1
            action = (a0, a1)[signal]
            wrong = action != state
            had_pair |= previous_wrong and wrong
            previous_wrong = wrong
            odds = next_odds[action]
        correct += action == state
        pairs += had_pair
        recovered += had_pair and action == state
    return correct, dependent, pairs, recovered


def main():
    for name, types in (("classic", CLASSIC), ("mixed", MIXED)):
        for seed in SEEDS:
            correct, dependent, pairs, recovered = simulate(types, seed)
            print(
                f"{name} seed={seed}: correct={correct}/{TRIALS} "
                f"({correct / TRIALS:.6f}), dependent={dependent}/{TRIALS} "
                f"({dependent / TRIALS:.6f}), "
                f"pairs={pairs}, recovered={recovered}"
            )


if __name__ == "__main__":
    main()
