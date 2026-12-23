#!/usr/bin/env python3
"""Focused checks for the independent exp007 replication."""

import importlib.util
import math
from collections import Counter, defaultdict
from pathlib import Path
import unittest


SCRIPT = (
    Path(__file__).resolve().parent.parent
    / "copilot_replication"
    / "exp007_replication.py"
)
SPEC = importlib.util.spec_from_file_location("exp007_replication", SCRIPT)
replication = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(replication)


class ReplicationTests(unittest.TestCase):
    def test_projection_set_excludes_complete_true_input(self):
        candidates = replication.projections()
        self.assertEqual(len(candidates), 27)
        self.assertEqual(len(set(candidates)), 27)
        self.assertTrue(
            all(not {-1, 0, 1}.issubset(projection) for projection in candidates)
        )

    def test_rule_generation_and_seeded_initial_row(self):
        self.assertEqual(replication.run_rule(204)[0], replication.run_rule(0)[0])
        self.assertEqual(replication.run_rule(204)[0], replication.run_rule(255)[0])
        identity = replication.run_rule(204)
        self.assertTrue(all(row == identity[0] for row in identity))

    def test_packing_is_most_significant_bit_first(self):
        self.assertEqual(replication.packed_grid([[1, 0, 1, 0, 0, 1, 0, 1]]), b"\xa5")

    def test_known_projection_errors(self):
        for rule, projection in (
            (240, (-1,)),
            (170, (1,)),
            (90, (-1, 1)),
            (204, (0,)),
            (0, (2,)),
            (255, (-2,)),
        ):
            error = replication.projection_errors(
                replication.run_rule(rule, width=32, steps=24),
                [projection],
            )[0]
            self.assertEqual(error, 0.0, (rule, projection, error))

    def test_projection_errors_match_direct_bucket_counting(self):
        grid = replication.run_rule(30, width=8, steps=6)
        projections = replication.projections()
        buckets = [defaultdict(Counter) for _ in projections]
        for row, following in zip(grid, grid[1:]):
            for index, target in enumerate(following):
                for projection, counts in zip(projections, buckets):
                    context = tuple(
                        row[(index + offset) % len(row)] for offset in projection
                    )
                    counts[context][target] += 1
        denominator = (len(grid) - 1) * len(grid[0])
        expected = [
            sum(sum(counts.values()) - max(counts.values()) for counts in projection.values())
            / denominator
            for projection in buckets
        ]
        actual = replication.projection_errors(grid, projections)
        for got, want in zip(actual, expected):
            self.assertAlmostEqual(got, want)

    def test_average_ranks_and_spearman_ties(self):
        self.assertEqual(replication.ranks([10, 10, 30]), [1.5, 1.5, 3.0])
        self.assertAlmostEqual(
            replication.spearman([1, 1, 2], [1, 2, 3]),
            1.5 / math.sqrt(3),
        )

    def test_both_rank_dispersion_definitions(self):
        errors_by_rule = [
            [1, 4, 1],
            [2, 3, 2],
            [3, 2, 3],
            [4, 1, 4],
        ]
        within_rule = replication.rank_dispersion_within_rule(errors_by_rule)
        within_projection = replication.rank_dispersion_within_projection(
            errors_by_rule
        )
        self.assertAlmostEqual(within_rule[0], math.sqrt(0.5))
        self.assertAlmostEqual(within_projection[0], math.sqrt(2.0))


if __name__ == "__main__":
    unittest.main()
