"""Exp246: shape of the GF(2) sparse-matrix cliff F(d), d = n p - ln n.

Low-p side model: F(d) = C * exp(-2 e^-d), C = prod(1-2^-k) = 0.288788...
(isolated rows and columns, each Poisson(e^-d), must both be absent).
High-p side (q=1-p, d = n q - ln n): model
F_high(d) = C * [e^-lam (1+lam)]^2, lam = e^-d (at most one all-ones row
and at most one all-ones column).

Matrices are generated exactly: K ~ Binomial(n^2, p), then a uniform
K-subset of positions. Rank over GF(2) by bitmask Gaussian elimination.
High-p side: all-ones matrix XOR sparse flip matrix with density q.
"""
import math
import random
import statistics
import sys

C = 1.0
for _k in range(1, 60):
    C *= (1.0 - 2.0 ** -_k)


def gf2_rank(rows, n):
    basis = {}
    rank = 0
    for row in rows:
        x = row
        while x:
            b = x.bit_length() - 1
            if b in basis:
                x ^= basis[b]
            else:
                basis[b] = x
                rank += 1
                break
    return rank


def sparse_rows(rng, n, p):
    k = rng.binomialvariate(n * n, p)
    rows = [0] * n
    for pos in rng.sample(range(n * n), k):
        rows[pos // n] |= 1 << (pos % n)
    return rows


def measure(rng, n, d, side, trials):
    if side == "low":
        p = (math.log(n) + d) / n
    else:
        p = (math.log(n) + d) / n  # flip density q
    full = (1 << n) - 1
    nonsing = 0
    coranks = []
    for _ in range(trials):
        rows = sparse_rows(rng, n, p)
        if side == "high":
            rows = [full ^ r for r in rows]
        cr = n - gf2_rank(rows, n)
        coranks.append(cr)
        if cr == 0:
            nonsing += 1
    f = nonsing / trials
    se = math.sqrt(max(f * (1 - f), 1e-12) / trials)
    if side == "low":
        model = C * math.exp(-2.0 * math.exp(-d))
    else:
        lam = math.exp(-d)
        model = C * (math.exp(-lam) * (1 + lam)) ** 2
    print(f"{side} n={n} d={d:+.0f} trials={trials}: F={f:.5f} SE={se:.5f} "
          f"model={model:.5f} diff_in_SE={(f - model) / se:+.2f} "
          f"corank_mean={statistics.mean(coranks):.3f} "
          f"corank_median={statistics.median(coranks):.0f} "
          f"corank_sd={statistics.pstdev(coranks):.3f}", flush=True)
    return f


def main():
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    trials = int(3000 * scale)
    rng = random.Random(246001)
    for d in (-1, 0, 1, 2, 3, 4):
        measure(rng, 128, d, "low", trials)
    for d in (1, 2):
        measure(rng, 64, d, "low", trials)
    for d in (0, 1, 2, 4):
        measure(rng, 128, d, "high", trials)
    rng2 = random.Random(246002)
    measure(rng2, 128, 1, "low", trials)


if __name__ == "__main__":
    main()
