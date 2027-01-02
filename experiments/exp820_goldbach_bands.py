#!/usr/bin/env python3
"""exp820 (follow-up of exp819): Goldbach band ratios for mod p and
residual trend with scale, even n up to 200000.

Predictions: band ratio for p|n vs p∤n equals (p-1)/(p-2) multiplicatively
(105|n vs gcd(n,105)=1 -> 3.2); actual/simplified-HL mean ratio decreases
with scale (finite-size g(L)); relative residual sd vs HL integral form
is Poisson-scale.
"""
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp819_goldbach_comet import (C2, sieve, goldbach_counts, singular,
                                   g_of_n)


def band_ratio(r, ns, cond):
    a = [r[n] for n in ns if cond(n)]
    b = [r[n] for n in ns if not cond(n)]
    return statistics.fmean(a) / statistics.fmean(b), len(a), len(b)


def main():
    N = 200000
    primes = sieve(N)
    r = goldbach_counts(N, primes)
    ns = list(range(10000, 100001, 2))
    for p in (3, 5, 7, 11, 13, 17):
        ratio, na, nb = band_ratio(r, ns, lambda n, p=p: n % p == 0)
        print(f"mod{p}: ratio={ratio:.4f} theory={(p - 1) / (p - 2):.4f} "
              f"counts={na}/{nb}")
    a = [r[n] for n in ns if n % 105 == 0]
    b = [r[n] for n in ns if math.gcd(n, 105) == 1]
    print(f"105|n vs gcd(n,105)=1: ratio={statistics.fmean(a) / statistics.fmean(b):.4f} "
          f"means={statistics.fmean(a):.1f}/{statistics.fmean(b):.1f} "
          f"counts={len(a)}/{len(b)}")
    for lo, hi in ((10000, 50000), (50000, 100000), (100000, 200000)):
        nn = list(range(lo, hi + 1, 2))
        vals = [r[n] for n in nn]
        simple = [C2 * n / math.log(n) ** 2 * singular(n, primes) for n in nn]
        integral = [s * g_of_n(n) for s, n in zip(simple, nn)]
        resid = [v / m for v, m in zip(vals, integral)]
        print(f"bin {lo}-{hi}: mean r={statistics.fmean(vals):.2f} "
              f"actual/simple={statistics.fmean(vals) / statistics.fmean(simple):.4f} "
              f"actual/integral={statistics.fmean(vals) / statistics.fmean(integral):.4f} "
              f"resid sd={statistics.pstdev(resid):.4f} "
              f"resid median={statistics.median(resid):.4f} "
              f"frac resid<0.8={sum(1 for x in resid if x < 0.8) / len(resid):.5f} "
              f"max resid={max(resid):.3f} min resid={min(resid):.3f}")


if __name__ == "__main__":
    main()
