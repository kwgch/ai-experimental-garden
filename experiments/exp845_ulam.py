#!/usr/bin/env python3
"""exp845: Ulam numbers, gap distribution vs iid geometric alternative.

Ulam sequence: start (1, 2); each next term is the smallest integer
greater than the previous term that has exactly one representation as
a sum of two distinct earlier terms. Density is conjectured ~0.074,
so the mean gap should be ~13.5. Question: is the typical (median)
gap anywhere near the mean, or do small gaps cluster (compensated by
large voids), unlike an iid Bernoulli set of the same density whose
gaps are geometric (median 10, P(gap<=2)=0.143 at p=0.074)?
Robustness variant: generalized Ulam starting pair (1, 3).
"""
import bisect
import random
import statistics


def generate(limit, start=(1, 2)):
    """All Ulam(start) numbers <= limit, exact via pair-sum counts."""
    counts = [0] * (limit + 1)
    ulam = []
    for u in start:
        if u > limit:
            break
        # register pair sums of u with earlier terms
        k = bisect.bisect_right(ulam, limit - u)
        for v in ulam[:k]:
            counts[u + v] += 1
        ulam.append(u)
    x = ulam[-1] + 1
    while x <= limit:
        if counts[x] == 1:
            k = bisect.bisect_right(ulam, limit - x)
            for v in ulam[:k]:
                counts[x + v] += 1
            ulam.append(x)
        x += 1
    return ulam


def gap_stats(values):
    gaps = [b - a for a, b in zip(values, values[1:])]
    gaps_sorted = sorted(gaps)
    n = len(gaps)
    return {
        "count": len(values),
        "last": values[-1],
        "gaps": gaps,
        "mean_gap": statistics.fmean(gaps),
        "median_gap": statistics.median(gaps),
        "p90_gap": gaps_sorted[int(0.90 * (n - 1))],
        "p99_gap": gaps_sorted[int(0.99 * (n - 1))],
        "max_gap": gaps_sorted[-1],
        "frac_gap_le2": sum(1 for g in gaps if g <= 2) / n,
        "frac_gap_1": sum(1 for g in gaps if g == 1) / n,
        "odd_frac": sum(1 for v in values if v % 2) / len(values),
    }


def iid_stats(limit=100000, p=0.074, reps=20, seed=845):
    rng = random.Random(seed)
    medians, le2, maxes = [], [], []
    for _ in range(reps):
        values = [x for x in range(1, limit + 1) if rng.random() < p]
        st = gap_stats(values)
        medians.append(st["median_gap"])
        le2.append(st["frac_gap_le2"])
        maxes.append(st["max_gap"])
    return {
        "median_gap_mean": statistics.fmean(medians),
        "median_gap_sd": statistics.pstdev(medians),
        "frac_gap_le2_mean": statistics.fmean(le2),
        "frac_gap_le2_sd": statistics.pstdev(le2),
        "max_gap_mean": statistics.fmean(maxes),
        "max_gap_sd": statistics.pstdev(maxes),
    }


def main():
    limit = 100000
    values = generate(limit)
    st = gap_stats(values)
    print(f"ulam(1,2) limit={limit} count={st['count']} "
          f"density={st['count']/limit:.6f} last={st['last']}")
    print(f"mean_gap={st['mean_gap']:.4f} median_gap={st['median_gap']} "
          f"mean/median={st['mean_gap']/st['median_gap']:.4f} "
          f"p90={st['p90_gap']} p99={st['p99_gap']} max_gap={st['max_gap']}")
    print(f"frac_gap<=2={st['frac_gap_le2']:.4f} frac_gap==1={st['frac_gap_1']:.4f} "
          f"odd_frac={st['odd_frac']:.4f}")
    iid = iid_stats(limit)
    print(f"iid p=0.074 reps=20 median_gap={iid['median_gap_mean']:.3f}"
          f"(sd {iid['median_gap_sd']:.3f}) frac<=2={iid['frac_gap_le2_mean']:.4f}"
          f"(sd {iid['frac_gap_le2_sd']:.4f}) max_gap={iid['max_gap_mean']:.1f}"
          f"(sd {iid['max_gap_sd']:.1f})")
    var = generate(50000, start=(1, 3))
    vst = gap_stats(var)
    print(f"ulam(1,3) limit=50000 count={vst['count']} "
          f"density={vst['count']/50000:.6f} "
          f"density_ratio={(vst['count']/50000)/(st['count']/limit):.4f} "
          f"mean_gap={vst['mean_gap']:.4f} median_gap={vst['median_gap']} "
          f"max_gap={vst['max_gap']} odd_frac={vst['odd_frac']:.4f}")
    print("prefix:", values[:30])


if __name__ == "__main__":
    main()
