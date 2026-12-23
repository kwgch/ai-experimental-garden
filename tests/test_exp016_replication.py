#!/usr/bin/env python3
"""Focused tests for the independently specified experiment 016."""

import importlib.util
from itertools import combinations
from pathlib import Path
from math import isclose


path = Path(__file__).resolve().parent.parent / "copilot_replication" / "exp016_replication.py"
spec = importlib.util.spec_from_file_location("exp016_replication", path)
exp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exp)


def main():
    greedy, optimal = exp.coin_counts((1, 3, 4), 12)
    assert greedy[6] == 3 and optimal[6] == 2
    assert greedy[8] == optimal[8] == 2
    assert exp.pair_score(4, 8) == (2, 0)
    assert exp.pair_score(3, 4) == (1, 1)
    assert exp.ranks([4, 1, 1, 3]) == [4, 1.5, 1.5, 3]
    assert isclose(exp.spearman([1, 2, 2], [3, 1, 1]), -1.0)
    assert exp.spearman([1, 1], [1, 2]) is None
    for a, b, c in combinations(range(2, 9), 3):
        greedy, optimal = exp.coin_counts((1, a, b, c), 30)
        for amount in range(1, 31):
            possibilities = (
                i + j + k + amount - i * a - j * b - k * c
                for i in range(amount // a + 1)
                for j in range((amount - i * a) // b + 1)
                for k in range((amount - i * a - j * b) // c + 1)
            )
            assert optimal[amount] == min(possibilities)
            remaining = amount
            used = 0
            for coin in (c, b, a, 1):
                while remaining >= coin:
                    remaining -= coin
                    used += 1
            assert greedy[amount] == used
    rows = exp.experiment()
    assert len(rows) == 3654
    assert all(0 <= count <= 200 and excess >= 0 for count, excess, *_ in rows)
    assert all(not adjacent or predicted for _, _, _, predicted, adjacent in rows)
    print("all tests passed")


if __name__ == "__main__":
    main()
