#!/usr/bin/env python3
"""exp806 (follow-up to exp805): permanent sweeps.

- n sweep at p=0.5: does median/mean stay split (no self-averaging)?
- p=0.3 at n=12: sparser, R=10.31, CV=3.05, lognormal median/mean 0.311;
  P(permanent=0) and how badly the lognormal shape breaks.
- Bregman upper bound prod (r_i!)^(1/r_i) vs actual permanent, and
  corr(log per, sum log row sums): how much of the fluctuation is row sums?
"""
import math
import random
import statistics


def permanent_bits(rows, n):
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


def summarise(name, vals, expected):
    mean = statistics.fmean(vals)
    med = statistics.median(vals)
    sd = statistics.pstdev(vals)
    pos = [v for v in vals if v > 0]
    geo = math.exp(statistics.fmean(math.log(v) for v in pos)) if pos else 0.0
    print(f"{name}: reps={len(vals)} E={expected:.4g} mean/E={mean/expected:.4f} "
          f"median/E={med/expected:.4f} geo/E={geo/expected:.4f} "
          f"CV={sd/mean:.4f} zeros={len(vals)-len(pos)} "
          f"P0={(len(vals)-len(pos))/len(vals):.4f} max/E={max(vals)/expected:.3f}",
          flush=True)


def bern_vals(rng, n, p, reps):
    vals = []
    for _ in range(reps):
        rows = [sum(1 << j for j in range(n) if rng.random() < p)
                for _ in range(n)]
        vals.append(permanent_bits(rows, n))
    return vals


def main():
    rng = random.Random(8062027)
    for n, reps in ((6, 3000), (10, 1500), (14, 400)):
        vals = bern_vals(rng, n, 0.5, reps)
        summarise(f"bern{n}_p0.5", vals, math.factorial(n) / 2 ** n)

    n = 12
    vals = bern_vals(rng, n, 0.3, 1000)
    summarise("bern12_p0.3", vals, math.factorial(n) * 0.3 ** n)
    vals = bern_vals(rng, n, 0.7, 800)
    summarise("bern12_p0.7", vals, math.factorial(n) * 0.7 ** n)

    # Bregman bound + row-sum correlation at n=12, p=0.5
    ratios, logper, logrowsum = [], [], []
    for _ in range(1000):
        rows = [sum(1 << j for j in range(n) if rng.random() < 0.5)
                for _ in range(n)]
        per = permanent_bits(rows, n)
        rs = [bin(r).count("1") for r in rows]
        if per == 0 or min(rs) == 0:
            continue
        bound = math.exp(sum(math.lgamma(r + 1) / r for r in rs))
        ratios.append(per / bound)
        logper.append(math.log(per))
        logrowsum.append(sum(math.log(r) for r in rs))
    print(f"bregman: reps={len(ratios)} median_ratio={statistics.median(ratios):.4f} "
          f"mean_ratio={statistics.fmean(ratios):.4f} "
          f"q10={sorted(ratios)[len(ratios)//10]:.4f} "
          f"q90={sorted(ratios)[9*len(ratios)//10]:.4f}", flush=True)
    print(f"corr_logper_sumlogrowsum={statistics.correlation(logper, logrowsum):.4f}",
          flush=True)


if __name__ == "__main__":
    main()
