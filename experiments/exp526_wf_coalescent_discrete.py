#!/usr/bin/env python3
"""exp526 follow-up: discrete Wright-Fisher ancestry vs Kingman height.

n lineages in a population of size N; each generation every lineage picks a
parent uniformly in [0,N).  Multiple mergers break the binary-coalescence
premise, especially when n is comparable to N.  Question: does the scaled
height (generations / N) stay near the Kingman centre 2(1-1/n) anyway?
"""
import math
import random
import statistics


def expected_distinct(n, N):
    return N * (1.0 - (1.0 - 1.0 / N) ** n)


def simulate(n, N, reps, seed):
    rng = random.Random(seed)
    heights, first_distinct, any_multi, total_excess = [], [], 0, []
    for _ in range(reps):
        k = n
        gen = 0
        excess = 0
        multi = False
        while k > 1:
            parents = {rng.randrange(N) for _ in range(k)}
            distinct = len(parents)
            if gen == 0:
                first_distinct.append(distinct)
            drop = k - distinct
            if drop >= 2:
                multi = True
            if drop >= 1:
                excess += drop - 1  # mergers beyond the first in that generation
            k = distinct
            gen += 1
        heights.append(gen / N)
        total_excess.append(excess)
        any_multi += 1 if multi else 0
    return {
        "n": n, "N": N, "reps": reps,
        "height_mean": statistics.mean(heights),
        "height_se": statistics.stdev(heights) / math.sqrt(reps),
        "height_median": statistics.median(heights),
        "first_distinct_mean": statistics.mean(first_distinct),
        "p_any_multi": any_multi / reps,
        "excess_mean": statistics.mean(total_excess),
    }


def main():
    for N, reps, seed in [(200, 800, 526200), (2000, 800, 5262000)]:
        r = simulate(100, N, reps, seed)
        print(f"wf n=100 N={N} reps={reps} height_over_N mean={r['height_mean']:.4f} "
              f"se={r['height_se']:.4f} median={r['height_median']:.4f} "
              f"first_distinct={r['first_distinct_mean']:.2f} theory={expected_distinct(100, N):.2f} "
              f"p_any_multi={r['p_any_multi']:.4f} excess_mean={r['excess_mean']:.2f}", flush=True)


if __name__ == "__main__":
    main()
