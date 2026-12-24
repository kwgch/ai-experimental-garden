"""Specification-based checks for the independent replications."""

import math
import unittest

import exp021_replication as exp021
import exp022_replication as exp022
import exp023_replication as exp023


class ReplicationTests(unittest.TestCase):
    def test_ranks_and_selection(self):
        self.assertEqual(exp021.ranks([3, 1, 1, 2]), [4, 1.5, 1.5, 3])
        pairs = [(1, 3), (2, 2), (3, 1), (0, 0)]
        self.assertEqual(exp021.select(pairs, lambda x: sum(x), 0.5), pairs[:2])
        self.assertAlmostEqual(exp021.correlation([1, 2, 3], [3, 2, 1]), -1)

    def test_deterministic_queue_and_seed(self):
        self.assertEqual(exp022.simulate("det", "det", 7, n=100, warmup=10), (0, 0))
        self.assertEqual(exp022.simulate("exp", "exp", 7, n=100, warmup=10),
                         exp022.simulate("exp", "exp", 7, n=100, warmup=10))

    def test_binomial_and_kelly_edges(self):
        self.assertEqual(exp023.fraction(0, 20), 0)
        self.assertEqual(exp023.fraction(20, 20), 0.95)
        self.assertAlmostEqual(exp023.growth(0), 0)
        self.assertAlmostEqual(sum(exp023.binomial_probabilities(20, 0.6)), 1)
        self.assertAlmostEqual(exp023.binomial_probabilities(20, 0.6)[0], 0.4 ** 20)
        paths = exp023.binomial_probabilities(1000, 0.6)
        self.assertTrue(math.isclose(sum(paths), 1))
        self.assertEqual(exp023.loss_probability(0, paths), 0)
        self.assertAlmostEqual(exp023.loss_probability(0.2, paths),
                               sum(paths[:math.ceil(-1000 * math.log1p(-0.2)
                                                    / (math.log1p(0.2) - math.log1p(-0.2)))]))


if __name__ == "__main__":
    unittest.main()
