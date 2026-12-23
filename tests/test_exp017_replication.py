#!/usr/bin/env python3
"""Focused tests for the independent experiment 017 replication."""

import importlib.util
from pathlib import Path
import unittest


path = Path(__file__).resolve().parents[1] / "copilot_replication" / "exp017_replication.py"
spec = importlib.util.spec_from_file_location("exp017_replication", path)
exp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exp)


class WinnerTests(unittest.TestCase):
    def test_unanimous_ranking(self):
        self.assertEqual(exp.winners([[2, 1, 0]] * 51, 3), (2, 2, 2, 2))

    def test_majority_cycle_and_score_ties(self):
        rankings = [[0, 1, 2], [1, 2, 0], [2, 0, 1]] * 17
        self.assertEqual(exp.winners(rankings, 3), (0, 0, 0, None))

    def test_pairwise_ties_are_not_wins(self):
        self.assertEqual(exp.winners([[0, 1], [1, 0]], 2), (0, 0, 0, None))

    def test_plurality_can_differ_from_condorcet(self):
        rankings = [[0, 1, 2]] * 3 + [[1, 2, 0]] * 2 + [[2, 1, 0]] * 2
        self.assertEqual(exp.winners(rankings, 3), (1, 1, 0, 1))


if __name__ == "__main__":
    unittest.main()
