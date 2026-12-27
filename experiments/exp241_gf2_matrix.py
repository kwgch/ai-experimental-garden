"""Exp241: random binary matrix over GF(2): singularity and corank.

Theory: P(nonsingular) = prod_{k=1}^n (1-2^-k) -> 0.288788...
Corank d: P(d) = 2^{-d^2} prod_{i>=1}(1-2^-i) / prod_{i<=d}(1-2^-i)^2.
Rectangular (n+c) x n full column rank: prod_{j>c}(1-2^-j).
Rank by inserting row bitmasks into a basis keyed by highest set bit.
"""
import math
import random
import statistics
import sys
from collections import Counter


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


def trial(n, m, rng, sparse=False):
    # sparse: False (p=1/2), True (p=1/8), or (mode, k): AND k masks
    # gives p=2^-k, OR k masks gives p=1-2^-k
    mask = (1 << n) - 1
    rows = []
    for _ in range(m):
        x = rng.getrandbits(n)
        if sparse is True:
            x &= rng.getrandbits(n)
            x &= rng.getrandbits(n)
        elif sparse:
            mode, k = sparse
            for _ in range(k - 1):
                if mode == "and":
                    x &= rng.getrandbits(n)
                else:
                    x |= rng.getrandbits(n)
        rows.append(x & mask)
    return rank_of(rows)


def condition(n, m, trials, seed, sparse=False):
    rng = random.Random(seed)
    coranks = []
    full = 0
    for _ in range(trials):
        r = trial(n, m, rng, sparse)
        coranks.append(n - r)
        if r == n:
            full += 1
    p = full / trials
    se = math.sqrt(p * (1 - p) / trials)
    cnt = Counter(coranks)
    return dict(n=n, m=m, trials=trials, full_rate=p, se=se,
                corank_dist={d: cnt.get(d, 0) / trials for d in range(6)},
                mean_d=statistics.fmean(coranks),
                median_d=statistics.median(coranks),
                sd_d=statistics.pstdev(coranks))


def theory_prod(k_from=1, k_to=200):
    p = 1.0
    for k in range(k_from, k_to + 1):
        p *= 1 - 2.0 ** -k
    return p


def main():
    if "--smoke" in sys.argv:
        print("smoke", condition(16, 16, 200, seed=1))
        return
    r = condition(64, 64, 20000, seed=20261227)
    print(f"n64 square full={r['full_rate']:.4f} se={r['se']:.4f} "
          f"theory={theory_prod():.4f} dist=" +
          " ".join(f"d{d}={r['corank_dist'][d]:.4f}" for d in range(5)) +
          f" mean_d={r['mean_d']:.4f} median_d={r['median_d']} sd_d={r['sd_d']:.4f} "
          f"P(d>=2|d>=1)={(1-r['corank_dist'][0]-r['corank_dist'][1])/(1-r['corank_dist'][0]):.4f}")
    r2 = condition(64, 64, 20000, seed=777)
    print(f"n64 altseed full={r2['full_rate']:.4f} se={r2['se']:.4f} mean_d={r2['mean_d']:.4f}")
    for c in (1, 2, 5):
        r = condition(64, 64 + c, 20000, seed=20261227 + c)
        print(f"rect c={c} full={r['full_rate']:.4f} se={r['se']:.4f} "
              f"theory={theory_prod(c+1):.4f}")
    r = condition(8, 8, 40000, seed=20261227)
    print(f"n8 square full={r['full_rate']:.4f} se={r['se']:.4f} "
          f"theory={theory_prod(1, 8):.4f} mean_d={r['mean_d']:.4f}")
    r = condition(64, 64, 20000, seed=20261227, sparse=True)
    print(f"n64 sparse p=1/8 full={r['full_rate']:.4f} se={r['se']:.4f} "
          f"dist=" + " ".join(f"d{d}={r['corank_dist'][d]:.4f}" for d in range(5)) +
          f" mean_d={r['mean_d']:.4f} median_d={r['median_d']} sd_d={r['sd_d']:.4f}")
    r2 = condition(64, 64, 20000, seed=777, sparse=True)
    print(f"n64 sparse altseed full={r2['full_rate']:.4f} se={r2['se']:.4f}")
    # post-hoc sweep (disclosed): does p matter at all?
    for label, sp in [("p=1/16", ("and", 4)), ("p=1/4", ("and", 2)),
                      ("p=3/4", ("or", 2)), ("p=7/8", ("or", 3)),
                      ("p=15/16", ("or", 4))]:
        r = condition(64, 64, 20000, seed=20261227, sparse=sp)
        print(f"n64 {label} full={r['full_rate']:.4f} se={r['se']:.4f} "
              f"mean_d={r['mean_d']:.4f}")


if __name__ == "__main__":
    main()
