import itertools
import random
import unittest

from copilot_replication import exp018_replication as exp


class Experiment018Tests(unittest.TestCase):
    def test_sorts_all_small_permutations(self):
        for size in range(7):
            for values in itertools.permutations(range(size)):
                for sort in (exp.natural_merge_sort, exp.quick_sort, exp.heap_sort):
                    result, _ = sort(values)
                    self.assertEqual(result, list(range(size)))

    def test_comparison_counts(self):
        self.assertEqual(exp.natural_merge_sort([0, 1, 2, 3])[1], 3)
        self.assertEqual(exp.natural_merge_sort([3, 2, 1, 0])[1], 7)
        self.assertEqual(exp.natural_merge_sort([1, 0, 2])[1], 4)
        self.assertEqual(exp.quick_sort([0, 1, 2, 3])[1], 6)
        self.assertEqual(exp.quick_sort([3, 2, 1, 0])[1], 6)
        self.assertEqual(exp.heap_sort([0, 1, 2])[1], 3)
        self.assertEqual(exp.heap_sort([2, 1, 0])[1], 3)
        self.assertEqual(exp.heap_sort([0, 1])[1], 1)
        self.assertEqual(exp.heap_sort(range(256))[1], 3452)
        self.assertEqual(exp.heap_sort(range(255, -1, -1))[1], 3106)

    def test_disorder(self):
        self.assertEqual(exp.disorder([0, 1, 2, 3]), (0, 0, 0))
        self.assertEqual(exp.disorder([3, 2, 1, 0]), (1, 1, 2))
        self.assertEqual(exp.disorder([1, 0, 2, 3]), (1 / 6, 1 / 3, 0.5))

    def test_spearman_uses_average_tied_ranks(self):
        self.assertEqual(exp.ranks([3, 1, 1, 2]), [4, 1.5, 1.5, 3])
        self.assertAlmostEqual(exp.spearman([1, 1, 2], [1, 2, 3]), 3 ** 0.5 / 2)
        with self.assertRaises(ValueError):
            exp.spearman([1, 1], [1, 2])

    def test_generators_produce_reproducible_permutations(self):
        for family, levels in exp.LEVELS:
            for level in levels:
                first = exp.generate(family, level, random.Random(18))
                second = exp.generate(family, level, random.Random(18))
                self.assertEqual(first, second)
                self.assertEqual(sorted(first), list(range(exp.N)))

    def test_block_shuffle_stays_in_each_block(self):
        values = exp.generate("block", 16, random.Random(18))
        for start in range(0, exp.N, 16):
            self.assertEqual(sorted(values[start:start + 16]), list(range(start, start + 16)))


if __name__ == "__main__":
    unittest.main()
