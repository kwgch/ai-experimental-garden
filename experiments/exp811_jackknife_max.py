#!/usr/bin/env python3
"""exp811 (transfer B x G): jackknife variance of the sample maximum.

Motif B (summary-statistic separation / tail dominance, quantitative form
from exp805 permanent median/mean 0.59 and exp771 Chapman mean-rescue /
median-shift) carried to motif G substrate: variance estimation for the
maximum of n Uniform[0,1] draws.

Delete-one maxima take only two values: M (n-1 times) and the second
largest M2 (once), so the jackknife variance collapses to ((n-1)G/n)^2
with G = M - M2 the top spacing. G is exponential-shaped, hence the
estimator's mean/median split by ~4 while the true Var(M) sits between.
Alternative mechanism: jackknife variance of the sample mean on the same
samples (= s^2/n), a smooth statistic. Robustness: n=20.
"""
import math
import random
import statistics


def jackknife_var(values, stat):
    """Brute-force delete-one jackknife variance of stat(values)."""
    n = len(values)
    thetas = [stat(values[:i] + values[i + 1:]) for i in range(n)]
    mean = statistics.fmean(thetas)
    return (n - 1) / n * sum((t - mean) ** 2 for t in thetas)


def jack_var_max_from_gap(gap, n):
    return ((n - 1) * gap / n) ** 2


def true_var_max_uniform(n):
    return n / ((n + 1) ** 2 * (n + 2))


def exact_mean_ratio(n):
    # E[G^2] = 2/((n+1)(n+2)) for the top spacing of n uniform draws.
    return (2 / ((n + 1) * (n + 2))) * ((n - 1) / n) ** 2 / true_var_max_uniform(n)


def exact_median_ratio(n):
    med_g = 1 - 2 ** (-1 / n)
    return jack_var_max_from_gap(med_g, n) / true_var_max_uniform(n)


def simulate(n, reps, seed):
    rng = random.Random(seed)
    ratios, mean_ratios, gaps = [], [], []
    within2 = 0
    cover = 0
    tvar = true_var_max_uniform(n)
    for _ in range(reps):
        xs = [rng.random() for _ in range(n)]
        top1, top2 = sorted(xs, reverse=True)[:2]
        gap = top1 - top2
        gaps.append(gap)
        jv = jack_var_max_from_gap(gap, n)
        r = jv / tvar
        ratios.append(r)
        if 0.5 <= r <= 2.0:
            within2 += 1
        if top1 + 1.96 * math.sqrt(jv) >= 1.0:
            cover += 1
        # alternative mechanism: jackknife variance of the mean = s^2/n
        s2 = statistics.variance(xs)
        mean_ratios.append((s2 / n) / (1 / (12 * n)))
    return {
        "n": n, "reps": reps,
        "ratio_mean": statistics.fmean(ratios),
        "ratio_median": statistics.median(ratios),
        "ratio_se": statistics.pstdev(ratios) / math.sqrt(reps),
        "mean_over_median": statistics.fmean(ratios) / statistics.median(ratios),
        "within_factor2": within2 / reps,
        "cover_endpoint": cover / reps,
        "gap_mean": statistics.fmean(gaps),
        "gap_median": statistics.median(gaps),
        "alt_mean_ratio_mean": statistics.fmean(mean_ratios),
        "alt_mean_ratio_median": statistics.median(mean_ratios),
        "exact_mean_ratio": exact_mean_ratio(n),
        "exact_median_ratio": exact_median_ratio(n),
    }


def main():
    for n, reps, seed in [(100, 100000, 811), (20, 100000, 8120)]:
        r = simulate(n, reps, seed)
        print(f"n={r['n']} reps={r['reps']}")
        print(f"  jack var / true var: mean {r['ratio_mean']:.4f} (SE {r['ratio_se']:.4f}, "
              f"exact {r['exact_mean_ratio']:.4f})  median {r['ratio_median']:.4f} "
              f"(exact {r['exact_median_ratio']:.4f})")
        print(f"  mean/median of estimator {r['mean_over_median']:.3f}  "
              f"within factor2 {r['within_factor2']:.4f}  cover endpoint {r['cover_endpoint']:.4f}")
        print(f"  gap mean {r['gap_mean']:.5f} median {r['gap_median']:.5f}")
        print(f"  alt (mean stat): ratio mean {r['alt_mean_ratio_mean']:.4f} "
              f"median {r['alt_mean_ratio_median']:.4f}")


if __name__ == "__main__":
    main()
