#!/usr/bin/env python3
"""Focused tests for the independent experiment 020 replication."""

from fractions import Fraction
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "copilot_replication"))
from exp020_replication import CLASSIC, MIXED, decisions, public_update, simulate


def main():
    assert decisions(Fraction(3, 2), 60) == (0, 1)
    assert decisions(Fraction(2, 3), 60) == (0, 1)
    assert decisions(Fraction(9), 90) == (0, 1)
    assert decisions(Fraction(1, 9), 90) == (0, 1)
    assert decisions(Fraction(3, 2) + Fraction(1, 1000), 60) == (1, 1)
    assert decisions(Fraction(2, 3) - Fraction(1, 1000), 60) == (0, 0)

    rules, after = public_update(Fraction(1), CLASSIC)
    assert rules == ((0, 1),)
    assert after == (Fraction(2, 3), Fraction(3, 2))
    rules, after = public_update(Fraction(9, 4), CLASSIC)
    assert rules == ((1, 1),)
    assert after == (None, Fraction(9, 4))

    rules, after = public_update(Fraction(1), MIXED)
    assert rules == ((0, 1), (0, 1))
    assert after == (Fraction(37, 63), Fraction(63, 37))
    odds = Fraction(63, 37) ** 2
    rules, after = public_update(odds, MIXED)
    assert rules == ((1, 1), (0, 1))
    assert after == (odds / 9, odds * Fraction(99, 91))
    rules, after = public_update(1 / odds, MIXED)
    assert rules == ((0, 0), (0, 1))
    assert after == (Fraction(1, 1) / odds * Fraction(91, 99), 9 / odds)

    for types in (CLASSIC, MIXED):
        result = simulate(types, 42, trials=30, agents=20)
        assert result == simulate(types, 42, trials=30, agents=20)
        correct, dependent, pairs, recovered = result
        assert 0 <= recovered <= min(correct, pairs) <= 30
        assert 0 <= dependent <= 30 * 20
    print("experiment 020 tests passed")


if __name__ == "__main__":
    main()
