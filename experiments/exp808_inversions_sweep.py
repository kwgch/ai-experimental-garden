#!/usr/bin/env python3
"""exp808: follow-up sweep for exp807.

- sd scaling in n (exact formula + sim check)
- Mallows model (weight q^inv) via independent Lehmer components
- a-riffle shuffles via stable sort by random a-bit labels
  (inversion count of inverse permutation equals that of the original)
- derangement conditioning at n=50 (mean protected by reversal symmetry)
"""
import math
import random
import statistics
import sys

sys.path.insert(0, "/home/hatch/workspace/experimental-garden/experiments")
from exp807_inversions import inversions  # noqa: E402


def exact_sd(n):
    return math.sqrt(n * (n - 1) * (2 * n + 5) / 72)


def mallows_inv(rng, n, q):
    """Sum of independent truncated-geometric Lehmer components."""
    total = 0
    for i in range(1, n + 1):
        if i == 1:
            continue
        # P(L=k) proportional q^k, k=0..i-1; inverse CDF
        u = rng.random()
        # CDF(k) = (1-q^(k+1))/(1-q^i)
        k = int(math.log(1 - u * (1 - q ** i)) / math.log(q))
        total += min(k, i - 1)
    return total


def riffle_perm(rng, n, a):
    labels = [rng.randrange(1 << a) for _ in range(n)]
    return sorted(range(n), key=lambda x: labels[x])  # stable sort


def main():
    rng = random.Random(808)
    # n sweep: exact sd slope + sim at n=400
    ns = [10, 30, 100, 400]
    for n in ns:
        print(f"n={n} exact_mean={n * (n - 1) / 4:.1f} exact_sd={exact_sd(n):.2f}")
    slope = ((math.log(exact_sd(400)) - math.log(exact_sd(10)))
             / (math.log(400) - math.log(10)))
    print(f"sd_loglog_slope_10_400={slope:.4f}")
    n, reps = 400, 3000
    invs = []
    base = list(range(n))
    for _ in range(reps):
        perm = base[:]
        rng.shuffle(perm)
        invs.append(inversions(perm))
    print(f"sim n=400 mean={statistics.fmean(invs):.1f} "
          f"median={statistics.median(invs):.1f} sd={statistics.pstdev(invs):.2f}")

    # Mallows sweep
    for q in (0.9, 0.95, 0.99):
        vals = [mallows_inv(rng, 100, q) for _ in range(20000)]
        print(f"mallows q={q} mean={statistics.fmean(vals):.1f} "
              f"median={statistics.median(vals):.1f} sd={statistics.pstdev(vals):.2f} "
              f"se={statistics.pstdev(vals) / math.sqrt(len(vals)):.2f}")

    # riffle sweep
    for a in (1, 2, 3, 5, 7, 10):
        vals = [inversions(riffle_perm(rng, 100, a)) for _ in range(5000)]
        print(f"riffle a={a} mean={statistics.fmean(vals):.1f} "
              f"median={statistics.median(vals):.1f} sd={statistics.pstdev(vals):.2f} "
              f"se={statistics.pstdev(vals) / math.sqrt(len(vals)):.2f}")

    # derangement conditioning, n=50
    n = 50
    base = list(range(n))
    all_inv, der_inv = [], []
    while len(der_inv) < 8000:
        perm = base[:]
        rng.shuffle(perm)
        v = inversions(perm)
        all_inv.append(v)
        if all(perm[i] != i for i in range(n)):
            der_inv.append(v)
    print(f"n=50 all mean={statistics.fmean(all_inv):.1f} sd={statistics.pstdev(all_inv):.2f} "
          f"reps={len(all_inv)}")
    print(f"n=50 deranged mean={statistics.fmean(der_inv):.1f} "
          f"median={statistics.median(der_inv):.1f} sd={statistics.pstdev(der_inv):.2f} "
          f"sd_ratio={statistics.pstdev(der_inv) / exact_sd(50):.4f} reps={len(der_inv)}")


if __name__ == "__main__":
    main()
