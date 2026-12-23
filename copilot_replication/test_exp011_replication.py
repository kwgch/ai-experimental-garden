import random
import unittest

from exp011_replication import (
    first_success,
    interpolate_p50,
    neighborhood_masks,
    random_regular_graph,
    reaches_all_a,
)


class ReplicationTests(unittest.TestCase):
    def test_graph_is_simple_and_four_regular(self):
        for n in (5, 6, 101):
            graph = random_regular_graph(n, random.Random(42))
            for i, neighbors in enumerate(graph):
                self.assertEqual(len(neighbors), 4)
                self.assertNotIn(i, neighbors)
                for j in neighbors:
                    self.assertIn(i, graph[j])

    def test_synchronous_majority_and_cycles(self):
        graph = [{1, 2}, {0, 2}, {0, 1, 3, 4}, {2, 4}, {2, 3}]
        masks = neighborhood_masks(graph)
        self.assertTrue(reaches_all_a(masks, [0.1] * 5, 0.5))
        self.assertFalse(reaches_all_a(masks, [0.9] * 5, 0.5))
        self.assertFalse(reaches_all_a(masks, [0.1, 0.1, 0.9, 0.9, 0.9], 0.5))
        # A pair of vertices with no self vote alternates forever.
        self.assertFalse(reaches_all_a([2, 1], [0.1, 0.9], 0.5))

    def test_binary_search_matches_full_sweep(self):
        rng = random.Random(13)
        grid = tuple(i / 10 for i in range(11))
        for _ in range(5):
            masks = neighborhood_masks(random_regular_graph(21, rng))
            uniforms = [rng.random() for _ in masks]
            outcomes = [reaches_all_a(masks, uniforms, p) for p in grid]
            self.assertEqual(outcomes, sorted(outcomes))
            self.assertEqual(first_success(masks, uniforms, grid), outcomes.index(True))

    def test_p50_interpolation_and_missing_bracket(self):
        self.assertAlmostEqual(interpolate_p50([0.5, 0.6], [2, 6], 10), 0.575)
        self.assertEqual(interpolate_p50([0.5, 0.6], [2, 5], 10), 0.6)
        with self.assertRaises(ValueError):
            interpolate_p50([0.5, 0.6], [5, 6], 10)
        with self.assertRaises(ValueError):
            interpolate_p50([0.5, 0.6], [1, 2], 10)


if __name__ == "__main__":
    unittest.main()
