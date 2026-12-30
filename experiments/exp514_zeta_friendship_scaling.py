#!/usr/bin/env python3
"""exp514 follow-up: friendship paradox under zeta (discrete Pareto) degrees.

s=2.5 has infinite E[D^2]: edge-end mean should grow ~ n^(1/3) via the
finite-n max-degree cutoff, while median edge-end degree stays at 2.
s=3.5 converges. Summaries across reps use the median (heavy tail breaks
the mean of reps too).
"""
import bisect
import math
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp513_transfer_ab_friendship import metrics, pair_neighbour_sums


def zeta_cdf(s, kmax):
    cdf, acc = [], 0.0
    for k in range(1, kmax + 1):
        acc += k ** -s
        cdf.append(acc)
    return [c / acc for c in cdf]


def sample_zeta(cdf, n, rng):
    return [bisect.bisect_left(cdf, rng.random()) + 1 for _ in range(n)]


def main():
    for s, kmax in ((2.5, 1000000), (3.5, 100000)):
        cdf = zeta_cdf(s, kmax)
        for n, reps in ((1000, 40), (10000, 24), (100000, 10)):
            rows = []
            for rep in range(reps):
                rng = random.Random(1000003 * rep + int(s * 10) * 7919 + n)
                degs = sample_zeta(cdf, n, rng)
                if sum(degs) % 2:
                    degs[rng.randrange(n)] += 1
                nsum, ncnt = pair_neighbour_sums(degs, "random", rng)
                rows.append(metrics(degs, nsum, ncnt))
            def med(key):
                return statistics.median(r[key] for r in rows)
            def mean(key):
                return statistics.mean(r[key] for r in rows)
            print(f"s={s} n={n:6d} reps={reps} mean_deg_med={med('mean_deg'):.3f} "
                  f"edge_end_med={med('edge_end'):.3f} edge_end_mean={mean('edge_end'):.3f} "
                  f"med_edge_med={med('med_edge')} per_node_med={med('per_node_neigh'):.3f} "
                  f"frac_med={med('frac_paradox'):.3f} max_deg_med={med('max_deg'):.0f}",
                  flush=True)


if __name__ == "__main__":
    main()
