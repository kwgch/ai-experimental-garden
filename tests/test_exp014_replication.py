import math
import unittest
from fractions import Fraction

from copilot_replication.exp014_replication import (
    collatz_records,
    peak_ratio,
    ranks_doubled,
    spearman,
    top_starts,
)


class ReplicationTests(unittest.TestCase):
    def test_collatz_steps_and_peaks_include_start(self):
        records = collatz_records(7)
        self.assertEqual(records[0], (1, 0, 1))
        self.assertEqual(records[3], (4, 2, 4))
        self.assertEqual(records[5], (6, 8, 16))
        self.assertEqual(records[6], (7, 16, 52))

    def test_average_ranks_and_spearman_ties(self):
        self.assertEqual(ranks_doubled([5, 1, 5, 3]), [7, 2, 7, 4])
        self.assertAlmostEqual(spearman([1, 2, 2], [1, 1, 3]), 0.5)
        self.assertAlmostEqual(spearman([1, 2, 3], [3, 2, 1]), -1)
        with self.assertRaises(ValueError):
            spearman([1, 1], [1, 2])

    def test_exact_ratio_order_and_boundary_ties(self):
        records = [(3, 7, 6), (1, 7, 2), (2, 7, 4), (4, 0, 9)]
        self.assertEqual(top_starts(records, lambda r: r[1], 2), {1, 2})
        self.assertEqual(top_starts(records, peak_ratio, 2), {1, 4})
        self.assertEqual(peak_ratio(records[0]), Fraction(2, 1))
        large = 2 ** 60
        self.assertEqual(float(Fraction(large + 1, large)), 1.0)
        self.assertEqual(ranks_doubled([Fraction(1), Fraction(large + 1, large)]), [2, 4])

    def test_logarithm_preserves_ratio_ranks(self):
        ratios = [Fraction(1), Fraction(3, 2), Fraction(3, 2), Fraction(9)]
        self.assertEqual(ranks_doubled(ratios), ranks_doubled([math.log2(x) for x in ratios]))


if __name__ == "__main__":
    unittest.main()
