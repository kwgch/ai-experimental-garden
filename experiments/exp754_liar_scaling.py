"""exp754 (follow-up to exp753): strong-liar fraction vs size and omega.

Bands [1e3,1e4), [1e5,1e6), [1e7,1e8), 1500 odd composites each, 128 bases.
Stratify the middle band by omega (distinct prime factors), compare the
coprime-restricted liar fraction against all bases, and measure how often
the fixed bases 2,3,5,7 all pass.
"""
import math
import random
import statistics
from math import gcd

DET_BASES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37]


def is_prime(n):
    if n < 2:
        return False
    for p in DET_BASES:
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in DET_BASES:
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def is_strong_liar(a, n):
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    x = pow(a, d, n)
    if x in (1, n - 1):
        return True
    for _ in range(s - 1):
        x = x * x % n
        if x == n - 1:
            return True
    return False


def primes_upto(limit=10000):
    sieve = [True] * (limit + 1)
    sieve[0] = sieve[1] = False
    for i in range(2, int(limit ** 0.5) + 1):
        if sieve[i]:
            for j in range(i * i, limit + 1, i):
                sieve[j] = False
    return [i for i, v in enumerate(sieve) if v]


PRIMES = primes_upto()


def omega_and_phi(n):
    omega, phi, m = 0, n, n
    for p in PRIMES:
        if p * p > m:
            break
        if m % p == 0:
            omega += 1
            phi = phi // p * (p - 1)
            while m % p == 0:
                m //= p
    if m > 1:
        omega += 1
        phi = phi // m * (m - 1)
    return omega, phi


def sample_composites(rng, lo, hi, count):
    out = []
    while len(out) < count:
        n = rng.randrange(lo | 1, hi, 2)
        if not is_prime(n):
            out.append(n)
    return out


def band_stats(rng, lo, hi, count=1500, K=128):
    composites = sample_composites(rng, lo, hi, count)
    rows = []
    for n in composites:
        liars = coprime = coprime_liars = 0
        for _ in range(K):
            a = rng.randrange(1, n)
            liar = is_strong_liar(a, n)
            liars += liar
            if gcd(a, n) == 1:
                coprime += 1
                coprime_liars += liar
        omega, phi = omega_and_phi(n)
        rows.append({
            "n": n, "f": liars / K,
            "f_coprime": coprime_liars / coprime if coprime else 0.0,
            "omega": omega, "phi_ratio": (n - 1) / phi,
            "fixed_pass": all(is_strong_liar(a, n) for a in (2, 3, 5, 7)),
        })
    return rows


def main():
    rng = random.Random(754002)
    bands = {}
    for lo, hi in [(1_000, 10_000), (100_000, 1_000_000), (10_000_000, 100_000_000)]:
        rows = band_stats(rng, lo, hi)
        bands[lo] = rows
        fs = [r["f"] for r in rows]
        mean = statistics.fmean(fs)
        se = statistics.pstdev(fs) / math.sqrt(len(fs))
        print(f"band [{lo},{hi}): strong mean={mean:.6f} (SE {se:.6f}) "
              f"median={statistics.median(fs):.6f} max={max(fs):.6f} "
              f"P(f=0)={sum(1 for f in fs if f == 0) / len(fs):.4f} "
              f"E[f^4]={statistics.fmean([f ** 4 for f in fs]):.3e}")
    small = statistics.fmean([r["f"] for r in bands[1_000]])
    large = statistics.fmean([r["f"] for r in bands[10_000_000]])
    ratio = small / large if large > 0 else float("inf")
    print(f"mean ratio small/large band={ratio:.3f} "
          f"(large-band mean is 0 in sample: upper bound ~1/(1500*128))")

    mid = bands[100_000]
    for label, sel in [("omega=1", [r for r in mid if r["omega"] == 1]),
                       ("omega=2", [r for r in mid if r["omega"] == 2]),
                       ("omega>=3", [r for r in mid if r["omega"] >= 3])]:
        if sel:
            print(f"mid {label}: count={len(sel)} strong mean="
                  f"{statistics.fmean([r['f'] for r in sel]):.6f} median="
                  f"{statistics.median([r['f'] for r in sel]):.6f}")
    mean_all = statistics.fmean([r["f"] for r in mid])
    mean_cop = statistics.fmean([r["f_coprime"] for r in mid])
    print(f"mid coprime-restricted mean={mean_cop:.6f} all-base mean={mean_all:.6f} "
          f"ratio={mean_cop / mean_all:.3f} mean (n-1)/phi="
          f"{statistics.fmean([r['phi_ratio'] for r in mid]):.3f}")
    print(f"mid fixed bases 2,3,5,7 all pass: "
          f"{sum(r['fixed_pass'] for r in mid)}/{len(mid)}")


if __name__ == "__main__":
    main()
