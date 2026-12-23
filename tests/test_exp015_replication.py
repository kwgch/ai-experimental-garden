#!/usr/bin/env python3
"""Tests for the independent experiment 015 replication."""

import importlib.util
import math
from pathlib import Path

PATH = Path(__file__).resolve().parent.parent / "copilot_replication" / "exp015_replication.py"
spec = importlib.util.spec_from_file_location("exp015_replication", PATH)
exp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exp)


def main():
    assert exp.coin_counts(3, 4, 6)[5] == (3, 2)
    assert all(greedy == optimal for greedy, optimal in exp.coin_counts(2, 4))
    assert exp.average_ranks([3, 1, 1, 2]) == [4, 1.5, 1.5, 3]
    assert math.isclose(exp.spearman([1, 1, 2], [3, 3, 1]), -1.0)

    rows, maximum, maxima = exp.calculate()
    assert len(rows) == 406
    assert len({(a, b) for a, b, _, _, _ in rows}) == 406
    assert all(0 <= failures <= 200 for _, _, _, _, failures in rows)
    assert all(exp.coin_counts(a, b)[amount - 1][0]
               - exp.coin_counts(a, b)[amount - 1][1] == maximum
               for a, b, amount in maxima)
    print("all tests passed")


if __name__ == "__main__":
    main()
