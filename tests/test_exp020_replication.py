#!/usr/bin/env python3
"""Focused tests for the independent experiment 020 replication."""

from fractions import Fraction
import sys
from pathlib import Path
from unittest.mock import patch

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

    with patch("exp020_replication.random.Random") as random_class:
        random_class.return_value.random.side_effect = [
            0.1,  # State 1.
            0.1, 0.99,  # Weak, incorrect signal.
            0.1, 0.99,  # Weak, incorrect signal.
            0.95, 0.1,  # Strong, correct signal.
            0.1, 0.1,  # Weak, correct signal.
        ]
        assert simulate(MIXED, 42, trials=1, agents=4) == (1, 2, 1, 1)
        assert random_class.return_value.random.call_count == 9

    for types in (CLASSIC, MIXED):
        result = simulate(types, 42, trials=30, agents=20)
        assert result == simulate(types, 42, trials=30, agents=20)
        correct, dependent, pairs, recovered = result
        assert 0 <= recovered <= min(correct, pairs) <= 30
        assert 0 <= dependent <= 30 * 20
    print("experiment 020 tests passed")


if __name__ == "__main__":
    main()
