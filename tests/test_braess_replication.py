#!/usr/bin/env python3
"""Focused tests for the standalone experiment 019 replication."""

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "copilot_replication")
)

from exp019_replication import (  # noqa: E402
    coefficients_for_seed,
    solve_equilibrium,
    spearman,
)


class BraessReplicationTests(unittest.TestCase):
    def test_symmetric_network_has_equal_split_before_and_after(self):
        slopes = [1.0] * 5
        intercepts = [0.0] * 5
        before = solve_equilibrium(slopes, intercepts, (0, 1))
        after = solve_equilibrium(slopes, intercepts, (0, 1, 2))
        self.assertAlmostEqual(before["flows"][0], 0.5)
        self.assertAlmostEqual(before["flows"][1], 0.5)
        self.assertAlmostEqual(before["user_cost"], 1.0)
        self.assertEqual(after["flows"], [0.5, 0.5, 0.0])
        self.assertAlmostEqual(after["user_cost"], before["user_cost"])

    def test_equilibrium_obeys_used_route_and_unused_route_kkt_conditions(self):
        slopes = [2.0, 0.5, 1.5, 3.0, 0.75]
        intercepts = [0.3, 1.1, 0.8, 0.2, 2.0]
        result = solve_equilibrium(slopes, intercepts, (0, 1, 2))
        self.assertAlmostEqual(sum(result["flows"]), 1.0)
        self.assertTrue(all(flow >= 0 for flow in result["flows"]))
        used_costs = [
            cost for flow, cost in zip(result["flows"], result["route_costs"])
            if flow > 1e-10
        ]
        common_cost = sum(used_costs) / len(used_costs)
        self.assertTrue(all(math.isclose(cost, common_cost, abs_tol=1e-10)
                            for cost in used_costs))
        self.assertTrue(all(cost >= common_cost - 1e-10
                            for cost in result["route_costs"]))

    def test_seeded_generation_is_repeatable_and_has_expected_shape(self):
        first = list(coefficients_for_seed(19019, 3))
        second = list(coefficients_for_seed(19019, 3))
        self.assertEqual(first, second)
        self.assertEqual(len(first), 3)
        self.assertTrue(all(len(slopes) == len(intercepts) == 5
                            for slopes, intercepts in first))
        self.assertTrue(all(0.1 <= value <= 10
                            for pair in first for values in pair for value in values))

    def test_spearman_uses_average_tie_ranks(self):
        self.assertAlmostEqual(spearman([1, 2, 2, 4], [10, 20, 20, 40]), 1.0)
        self.assertAlmostEqual(spearman([1, 2, 3], [3, 2, 1]), -1.0)


if __name__ == "__main__":
    unittest.main()
