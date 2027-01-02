#!/usr/bin/env python3
"""exp805: permanent of random matrices (perfect-matching count).

Bernoulli(0.5) vs Uniform[0,1] have the same expected permanent n!/2^n,
but E[x^2]/E[x]^2 differs (2 vs 4/3), so the exact second-moment ratio
R = sum_k C(n,k) !(n-k)/n! r^k is e vs e^(1/3): CV 1.311 vs 0.629.
Question: does the median/mean split follow the lognormal guess
exp(-ln R / 2) (0.607 vs 0.846), i.e. same mean, different typical value?
Exp(1) entries are the alternative mechanism (r=2 like Bernoulli, but
continuous with a heavy tail). n=8 is the robustness variant.
"""
import math
import random
import statistics


def permanent_bits(rows, n):
    """Permanent of a 0-1 matrix given as row bitmasks, DP over subsets."""
    size = 1 << n
    dp = [0] * size
    dp[0] = 1
    for mask in range(size):
        val = dp[mask]
        if not val:
            continue
        row = bin(mask).count("1")
        if row >= n:
            continue
        avail = rows[row] & ~mask
        while avail:
            bit = avail & -avail
            dp[mask | bit] += val
            avail ^= bit
    return dp[size - 1]


def permanent_float(mat, n):
    size = 1 << n
    dp = [0.0] * size
    dp[0] = 1.0
    for mask in range(size):
        val = dp[mask]
        if val == 0.0:
            continue
        row = bin(mask).count("1")
        if row >= n:
            continue
        a = mat[row]
        rest = ~mask
        for j in range(n):
            if rest >> j & 1:
                x = a[j]
                if x:
                    dp[mask | (1 << j)] += val * x
    return dp[size - 1]


def summarise(name, vals, expected):
    vals_sorted = sorted(vals)
    mean = statistics.fmean(vals)
    med = statistics.median(vals)
    sd = statistics.pstdev(vals)
    q10 = vals_sorted[len(vals) // 10]
    q90 = vals_sorted[9 * len(vals) // 10]
    pos = [v for v in vals if v > 0]
    geo = math.exp(statistics.fmean(math.log(v) for v in pos)) if pos else 0.0
    zeros = len(vals) - len(pos)
    print(f"{name}: reps={len(vals)} E={expected:.4g} mean/E={mean/expected:.4f} "
          f"median/E={med/expected:.4f} geo/E={geo/expected:.4f} "
          f"CV={sd/mean:.4f} q10/E={q10/expected:.4f} q90/E={q90/expected:.4f} "
          f"zeros={zeros} max/E={max(vals)/expected:.3f}", flush=True)
    return mean, med


def main():
    rng = random.Random(8052027)
    n = 12
    expected = math.factorial(n) / 2 ** n

    vals = []
    for _ in range(1000):
        rows = [sum(1 << j for j in range(n) if rng.random() < 0.5)
                for _ in range(n)]
        vals.append(permanent_bits(rows, n))
    summarise("bern12_p0.5", vals, expected)

    vals = []
    for _ in range(1000):
        mat = [[rng.random() for _ in range(n)] for _ in range(n)]
        vals.append(permanent_float(mat, n))
    summarise("unif12", vals, expected)

    vals = []
    for _ in range(600):
        mat = [[rng.expovariate(1.0) for _ in range(n)] for _ in range(n)]
        vals.append(permanent_float(mat, n))
    summarise("exp12", vals, float(math.factorial(n)))

    n8 = 8
    vals = []
    for _ in range(2000):
        rows = [sum(1 << j for j in range(n8) if rng.random() < 0.5)
                for _ in range(n8)]
        vals.append(permanent_bits(rows, n8))
    summarise("bern8_p0.5", vals, math.factorial(n8) / 2 ** n8)


if __name__ == "__main__":
    main()
