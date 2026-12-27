"""Exp244 (follow-up Uncertainty243): where is the GF(2) sparsity cliff?

Hypothesis: governed by d = np - ln n (expected isolated rows/cols
n(1-p)^n ~ e^-d), not by p alone nor np alone.
Asymmetry: a zero row alone kills rank; an all-ones row (high-p side)
needs a second one to create a dependency.
Rank by inserting row bitmasks into a basis keyed by highest set bit.
"""
import math
import statistics
import sys
from collections import Counter

import numpy as np


def rank_of(rows):
    basis = {}
    rank = 0
    for x in rows:
        while x:
            b = x.bit_length() - 1
            if b in basis:
                x ^= basis[b]
            else:
                basis[b] = x
                rank += 1
                break
    return rank


def rows_from_p(n, p, rng):
    A = rng.random((n, n), dtype=np.float32) < p
    packed = np.packbits(A, axis=1)
    return [int.from_bytes(row.tobytes(), "big") for row in packed]


def condition(n, p, trials, seed, label=""):
    rng = np.random.default_rng(seed)
    coranks = []
    full = 0
    for _ in range(trials):
        r = rank_of(rows_from_p(n, p, rng))
        coranks.append(n - r)
        if r == n:
            full += 1
    rate = full / trials
    se = math.sqrt(rate * (1 - rate) / trials)
    cnt = Counter(coranks)
    print(f"{label} n={n} p={p:.6f} np={n*p:.3f} d={n*p-math.log(n):.3f} "
          f"trials={trials} full={rate:.4f} se={se:.4f} "
          f"mean_d={statistics.fmean(coranks):.4f} median_d={statistics.median(coranks)} "
          f"sd_d={statistics.pstdev(coranks):.4f} "
          f"P(d0)={cnt.get(0,0)/trials:.4f} P(d1)={cnt.get(1,0)/trials:.4f} "
          f"P(d>=2)={sum(v for k,v in cnt.items() if k>=2)/trials:.4f}", flush=True)
    return rate


def main():
    if "--smoke" in sys.argv:
        condition(64, 0.5, 200, seed=1, label="smoke-uniform")
        condition(256, math.log(256) / 256, 50, seed=1, label="smoke-d0")
        condition(1024, (math.log(1024) + 4) / 1024, 10, seed=1, label="smoke-d4-1024")
        return
    # d = np - ln n collapse, low-p side
    for d in (0.0, 4.0):
        for n, trials in ((64, 8000), (256, 4000), (1024, 1000)):
            condition(n, (math.log(n) + d) / n, trials, seed=20261227,
                      label=f"low-d{int(d)}")
    # fixed p recovery, both sides
    for n, trials in ((128, 6000), (256, 4000)):
        condition(n, 1 / 16, trials, seed=20261227, label="fixed-p1/16")
    for n, trials in ((128, 6000), (256, 4000)):
        condition(n, 15 / 16, trials, seed=20261227, label="fixed-p15/16")
    # high-p side at d=0 (q=1-p, nq=ln n), n=256 and n=64
    for n, trials in ((64, 8000), (256, 4000)):
        condition(n, 1 - math.log(n) / n, trials, seed=20261227, label="high-d0")
    # alt seed for headline d=4 n=256
    condition(256, (math.log(256) + 4) / 256, 4000, seed=777, label="low-d4-altseed")


if __name__ == "__main__":
    main()
