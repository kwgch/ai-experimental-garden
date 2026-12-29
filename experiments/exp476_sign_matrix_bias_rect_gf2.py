#!/usr/bin/env python3
"""exp476 (follow-up to 475): biased entries, rectangular, GF(2).

Bias p: equal row/column pairs have probability q^n with
q=p^2+(1-p)^2, opposite pairs (2p(1-p))^n, so equal pairs dominate.
Rectangular 14x12: equal rows do not drop the rank below 12; only
column dependencies matter, so rank deficiency should collapse.
GF(2): {0,1} matrices are singular with probability -> 0.711...,
far above the real singularity rate: the definition splits the rate.
"""
import math

import numpy as np


def mc_p(rng, n, trials, p_plus):
    out = 0
    done = 0
    while done < trials:
        t = min(4000, trials - done)
        mats = np.where(rng.random((t, n, n)) < p_plus, 1.0, -1.0)
        out += int(np.sum(np.abs(np.linalg.det(mats)) < 0.5))
        done += t
    p = out / trials
    return p, math.sqrt(p * (1 - p) / trials)


def rect_rank_deficient(rng, m, n, trials):
    """Fraction of m x n +-1 matrices with rank < n (float SVD tol)."""
    out = 0
    done = 0
    while done < trials:
        t = min(2000, trials - done)
        mats = rng.choice(np.array([-1.0, 1.0]), size=(t, m, n))
        svals = np.linalg.svd(mats, compute_uv=False)
        out += int(np.sum(svals[:, -1] < 1e-8))
        done += t
    p = out / trials
    return p, math.sqrt(p * (1 - p) / trials)


def gf2_singular(rng, n, trials):
    """Fraction of {0,1} matrices singular over GF(2), bit-packed rows."""
    sing = 0
    for _ in range(trials):
        rows = [int(x) for x in rng.integers(0, 1 << n, size=n)]
        rank = 0
        for col in range(n - 1, -1, -1):
            piv = next((i for i in range(rank, n) if (rows[i] >> col) & 1),
                       None)
            if piv is None:
                continue
            rows[rank], rows[piv] = rows[piv], rows[rank]
            for i in range(n):
                if i != rank and (rows[i] >> col) & 1:
                    rows[i] ^= rows[rank]
            rank += 1
        if rank < n:
            sing += 1
    p = sing / trials
    return p, math.sqrt(p * (1 - p) / trials)


def main():
    rng = np.random.default_rng(476)
    for p_plus, n, trials in ((0.5, 12, 40000), (0.6, 12, 40000),
                              (0.7, 10, 40000), (0.8, 12, 40000),
                              (0.9, 10, 20000)):
        p, se = mc_p(rng, n, trials, p_plus)
        q = p_plus ** 2 + (1 - p_plus) ** 2
        print(f"bias p={p_plus} n={n} P={p:.4f} se={se:.4f} "
              f"equal_pair_exp={2 * math.comb(n, 2) * q ** n:.4f} "
              f"opp_pair_exp={2 * math.comb(n, 2) * (2 * p_plus * (1 - p_plus)) ** n:.2e}")
    p, se = rect_rank_deficient(rng, 14, 12, 40000)
    print(f"rect 14x12 rank<12 P={p:.4f} se={se:.4f}")
    p, se = rect_rank_deficient(rng, 13, 12, 40000)
    print(f"rect 13x12 rank<12 P={p:.4f} se={se:.4f}")
    p, se = gf2_singular(rng, 10, 20000)
    theory = 1 - math.prod(1 - 2 ** (i - 10) for i in range(10))
    print(f"gf2 n=10 P={p:.4f} se={se:.4f} theory={theory:.4f}")


if __name__ == "__main__":
    main()
