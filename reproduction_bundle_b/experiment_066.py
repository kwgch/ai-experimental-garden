#!/usr/bin/env python3
"""Reproduce experiment 066: secretary stopping thresholds."""

from bisect import bisect_left
from fractions import Fraction
import math
import random
import sys


THRESHOLDS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 1.0 / math.e, 0.4, 0.5, 0.6, 0.7)
CASES = ((1000, 15_000, 66_001_000), (100, 60_000, 66_000_100))


class Moments:
    """Online mean and sample standard error."""

    __slots__ = ("count", "mean", "m2")

    def __init__(self):
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0

    def add(self, value):
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (value - self.mean)

    @property
    def standard_error(self):
        if self.count < 2:
            return 0.0
        sample_variance = self.m2 / (self.count - 1)
        return math.sqrt(sample_variance / self.count)


def rejection_count(x, n):
    return math.floor(x * n)


def exact_success_probability(n, r):
    """Exact probability for the specified record rule and last-candidate fallback."""
    if r == 0 or r == n:
        return Fraction(1, n)
    return Fraction(r, n) * sum(
        (Fraction(1, k) for k in range(r, n)),
        Fraction(0, 1),
    )


def select_index(candidates, record_indices, r):
    if r == 0:
        return 0
    record_offset = bisect_left(record_indices, r)
    if record_offset < len(record_indices):
        return record_indices[record_offset]
    return len(candidates) - 1


def simulate_case(n, trials, seed):
    rng = random.Random(seed)
    settings = [(x, rejection_count(x, n)) for x in THRESHOLDS]
    success_stats = [Moments() for _ in settings]
    value_stats = [Moments() for _ in settings]

    # Each trial consumes exactly n random() draws, in candidate order. Every
    # threshold uses that same generated sequence; strategy evaluation consumes
    # no randomness.
    for _ in range(trials):
        candidates = [rng.random() for _ in range(n)]
        best_index = max(range(n), key=candidates.__getitem__)
        record_indices = []
        running_max = candidates[0]
        for index in range(1, n):
            candidate = candidates[index]
            if candidate > running_max:
                running_max = candidate
                record_indices.append(index)

        for setting_index, (x, r) in enumerate(settings):
            accepted_index = select_index(candidates, record_indices, r)
            success_stats[setting_index].add(float(accepted_index == best_index))
            value_stats[setting_index].add(candidates[accepted_index])

    return [
        (x, r, success_stats[i], value_stats[i], exact_success_probability(n, r))
        for i, (x, r) in enumerate(settings)
    ]


def format_fraction(value):
    return f"{float(value):.12f}"


def print_results(stream=sys.stdout):
    print("Experiment 066 — Secretary stopping thresholds", file=stream)
    print("Candidate values: iid Uniform(0,1); independent stream per n.", file=stream)
    print(
        "Each trial draws n values in order; all thresholds reuse that sequence. "
        "PRNG: Python standard-library random.Random (MT19937), seeds 66001000 "
        "for n=1000 and 66000100 for n=100; exactly n random() draws per trial, "
        "trial-major, candidate-major. Strategy evaluation draws no randomness.",
        file=stream,
    )
    print(
        "Reject r=floor(x*n), then accept the first strict record; if none, "
        "take the last candidate. For r=0 take the first candidate. Ties are "
        "resolved by earliest maximum; records require strict increase. "
        "Reported SEs are sample SD/sqrt(trials); values are rounded to 12 "
        "decimal places (round-half-even via Python formatting).",
        file=stream,
    )

    all_results = {}
    for n, trials, seed in CASES:
        rows = simulate_case(n, trials, seed)
        all_results[n] = rows
        print(f"\nn={n}, trials={trials}, seed={seed}", file=stream)
        print("x\tr\tMC P(best)\tSE P(best)\tmean accepted value\tSE mean\tExact P(best)", file=stream)
        for x, r, success, value, exact in rows:
            print(
                f"{x:.12g}\t{r}\t{success.mean:.12f}\t"
                f"{success.standard_error:.12f}\t{value.mean:.12f}\t"
                f"{value.standard_error:.12f}\t{format_fraction(exact)}",
                file=stream,
            )

    exacts_1000 = [exact_success_probability(1000, r) for r in range(1, 1000)]
    p200 = exact_success_probability(1000, 200)
    p500 = exact_success_probability(1000, 500)
    print("\nn=1000 exact-threshold summaries", file=stream)
    print(
        "maximum exact P(best), r=1..999: "
        f"{format_fraction(max(exacts_1000))} "
        f"(attained at r={max(range(1, 1000), key=lambda r: exact_success_probability(1000, r))})",
        file=stream,
    )
    print(
        "maximum minus min(exact P(best) at r=200 and r=500): "
        f"{format_fraction(max(exacts_1000) - min(p200, p500))}",
        file=stream,
    )


def self_test():
    # Exhaustive finite permutations provide an independent check of the
    # closed-form success probability, including both endpoint thresholds.
    from itertools import permutations

    for n in range(2, 8):
        for r in range(n + 1):
            successes = 0
            total = 0
            for order in permutations(range(n)):
                total += 1
                records = []
                best_so_far = order[0]
                for index in range(1, n):
                    if order[index] > best_so_far:
                        records.append(index)
                        best_so_far = order[index]
                accepted = select_index(order, records, r)
                successes += order[accepted] == n - 1
            assert Fraction(successes, total) == exact_success_probability(n, r), (n, r)

    # Repeated simulation with the same inputs must produce identical output.
    first = simulate_case(10, 25, 12345)
    second = simulate_case(10, 25, 12345)
    assert [
        (x, r, s.mean, s.standard_error, v.mean, v.standard_error, p)
        for x, r, s, v, p in first
    ] == [
        (x, r, s.mean, s.standard_error, v.mean, v.standard_error, p)
        for x, r, s, v, p in second
    ]
    print("Self-test passed: exhaustive exact probabilities and deterministic simulation.")


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--self-test":
        self_test()
    elif len(sys.argv) == 1:
        print_results()
    else:
        raise SystemExit(f"Usage: {sys.argv[0]} [--self-test]")
