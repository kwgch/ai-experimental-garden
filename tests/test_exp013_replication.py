#!/usr/bin/env python3
"""Focused tests for the independent experiment 013 implementation."""

import random
import sys
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parent.parent / "copilot_replication")
)

from exp013_replication import (  # noqa: E402
    attractor_metrics,
    average_ranks,
    damage_lambda,
    generate_network,
    spearman,
    successor_map,
)


def main():
    inputs = [[0], [1]]
    identity_tables = [0b10, 0b10]
    successors = successor_map(2, inputs, identity_tables)
    assert successors == [0, 1, 2, 3]
    assert attractor_metrics(successors) == (4, 1.0, 4.0)
    assert damage_lambda(successors, 2) == 1.0

    successors = [1, 0, 2, 2]
    count, weighted_period, effective_count = attractor_metrics(successors)
    assert count == 2
    assert weighted_period == 1.5
    assert effective_count == 2.0

    assert average_ranks([1, 2, 2, 4]) == [1.0, 2.5, 2.5, 4.0]
    assert spearman([1, 2, 2, 4], [1, 2, 2, 4]) == 1.0
    assert spearman([1, 2, 2, 4], [4, 2, 2, 1]) == -1.0

    first = generate_network(5, 3, random.Random(42))
    second = generate_network(5, 3, random.Random(42))
    assert first == second
    node_inputs, truth_tables = first
    assert all(len(set(node_inputs[i])) == 3 for i in range(5))
    assert all(0 <= table < (1 << 8) for table in truth_tables)
    print("experiment 013 tests passed")


if __name__ == "__main__":
    main()
