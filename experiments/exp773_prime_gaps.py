#!/usr/bin/env python3
"""exp773: prime gaps in [1e6,1e7) vs inhomogeneous Poisson (Cramer) model.

Exact sieve enumeration. Alternative mechanism: Poisson process with rate
1/ln x by thinning. Robustness range [1e5,1e6).
"""
import math
import random
import statistics


def primes_upto(n):
    sieve = bytearray(b"\x01") * (n + 1)
    sieve[0:2] = b"\x00\x00"
    for i in range(2, int(n ** 0.5) + 1):
        if sieve[i]:
            step = i
            start = i * i
            sieve[start:n + 1:step] = b"\x00" * ((n - start) // step + 1)
    return [i for i, v in enumerate(sieve) if v]


def gaps_in(primes, lo, hi):
    """Gaps p_{i+1}-p_i for primes p_i in [lo,hi), with p_i list."""
    starts = []
    gaps = []
    for a, b in zip(primes, primes[1:]):
        if lo <= a < hi:
            starts.append(a)
            gaps.append(b - a)
    return starts, gaps


def gap_stats(gaps):
    mean = statistics.fmean(gaps)
    sd = statistics.pstdev(gaps)
    return {
        "n": len(gaps),
        "mean": mean,
        "median": statistics.median(gaps),
        "sd": sd,
        "cv": sd / mean,
        "max": max(gaps),
        "frac2": sum(1 for g in gaps if g == 2) / len(gaps),
        "frac6": sum(1 for g in gaps if g == 6) / len(gaps),
        "gt120": sum(1 for g in gaps if g > 120),
        "gt140": sum(1 for g in gaps if g > 140),
    }


def poisson_process_gaps(lo, hi, rng):
    """Inhomogeneous Poisson rate 1/ln x via thinning of homogeneous rate."""
    lam_max = 1.0 / math.log(lo)
    x = float(lo)
    events = []
    while True:
        x += rng.expovariate(lam_max)
        if x >= hi:
            break
        if rng.random() < math.log(lo) / math.log(x):
            events.append(x)
    return [b - a for a, b in zip(events, events[1:])]


def main():
    primes = primes_upto(10_000_000)
    print(f"pi(1e7)={len(primes)}")
    for lo, hi in [(1_000_000, 10_000_000), (100_000, 1_000_000)]:
        starts, gaps = gaps_in(primes, lo, hi)
        st = gap_stats(gaps)
        imax = gaps.index(st["max"])
        print(f"range [{lo},{hi}) n_gaps={st['n']} mean={st['mean']:.4f} "
              f"median={st['median']} sd={st['sd']:.4f} cv={st['cv']:.4f} "
              f"max={st['max']} at p={starts[imax]} "
              f"max/(ln p)^2={st['max']/math.log(starts[imax])**2:.4f} "
              f"frac2={st['frac2']:.5f} frac6={st['frac6']:.5f} "
              f"ratio6/2={st['frac6']/st['frac2']:.4f} "
              f"gt120={st['gt120']} gt140={st['gt140']}")
    rng = random.Random(20270102)
    maxs, cvs, meds = [], [], []
    for rep in range(20):
        gaps = poisson_process_gaps(1_000_000, 10_000_000, rng)
        st = gap_stats(gaps)
        maxs.append(st["max"]); cvs.append(st["cv"]); meds.append(st["median"])
        print(f"poisson rep{rep} n={st['n']} mean={st['mean']:.3f} "
              f"median={st['median']:.3f} cv={st['cv']:.4f} max={st['max']:.1f}")
    print(f"poisson summary: max median={statistics.median(maxs):.1f} "
          f"max range=[{min(maxs):.1f},{max(maxs):.1f}] "
          f"max sd={statistics.pstdev(maxs):.1f} "
          f"cv mean={statistics.fmean(cvs):.4f} cv sd={statistics.pstdev(cvs):.4f} "
          f"median-of-gaps mean={statistics.fmean(meds):.3f}")


if __name__ == "__main__":
    main()
