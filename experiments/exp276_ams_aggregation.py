#!/usr/bin/env python3
"""exp276 (follow-up, Uncertainty275): AMS F2 aggregation methods.

Single AMS estimator X^2/F2 for uniform frequencies is chi2_1-shaped:
mean 1, median 0.455, sd sqrt(2). Compare aggregation of many estimators
on identical samples: mean / median / trimmed mean (k=101) and
median-of-means (21 groups x 21) vs plain mean of 441.
Robustness: heavy item (concentrated) and biased signs p=0.6.
Center check: item count n, estimator count k; mean/median/sd/SE separated.
"""
import math
import random
import statistics


def uniform_estimators(rng, n, count):
    """X = sum of n Rademacher signs; estimator X^2/n (F2=n)."""
    out = []
    for _ in range(count):
        pop = rng.getrandbits(n).bit_count()
        x = 2 * pop - n
        out.append(x * x / n)
    return out


def heavy_estimators(rng, n, count):
    """One item with frequency n plus n unit items. F2 = n^2 + n."""
    f2 = n * n + n
    out = []
    for _ in range(count):
        pop = rng.getrandbits(n).bit_count()
        x_unit = 2 * pop - n
        s_heavy = 1 if rng.getrandbits(1) else -1
        x = n * s_heavy + x_unit
        out.append(x * x / f2)
    return out


def biased_estimators(rng, n, count, p=0.6):
    """Signs +1 with prob p. Estimator X^2/n, X mean n(2p-1)."""
    out = []
    for _ in range(count):
        k = rng.binomialvariate(n, p)
        x = 2 * k - n
        out.append(x * x / n)
    return out


def summarize(name, values):
    m = statistics.fmean(values)
    sd = statistics.pstdev(values)
    med = statistics.median(values)
    se = sd / math.sqrt(len(values))
    print(f"{name}: trials={len(values)} mean={m:.4f} (SE {se:.4f}) "
          f"median={med:.4f} sd={sd:.4f}")
    return m, sd


def aggregate_trials(pool, k, trials):
    means, medians, trimmed = [], [], []
    trim = k // 10
    for t in range(trials):
        sample = pool[t * k:(t + 1) * k]
        means.append(statistics.fmean(sample))
        s = sorted(sample)
        medians.append(s[k // 2])
        trimmed.append(statistics.fmean(s[trim:k - trim]))
    return means, medians, trimmed


def mom_trials(pool, groups, per_group, trials):
    k = groups * per_group
    moms, plain = [], []
    for t in range(trials):
        sample = pool[t * k:(t + 1) * k]
        group_means = [statistics.fmean(sample[g * per_group:(g + 1) * per_group])
                       for g in range(groups)]
        moms.append(statistics.median(group_means))
        plain.append(statistics.fmean(sample))
    return moms, plain


def main():
    n = 10000
    rng = random.Random(276)
    print(f"n={n} uniform; single-estimator theory mean=1 median=0.455 sd=1.414")

    trials101 = 8000
    pool = uniform_estimators(rng, n, 101 * trials101)
    singles = pool[:20000]
    summarize("single estimator (first 20000)", singles)
    means, medians, trimmed = aggregate_trials(pool, 101, trials101)
    summarize("mean of 101", means)
    summarize("median of 101", medians)
    summarize("trimmed mean of 101 (10%)", trimmed)

    trials_mom = 4000
    pool2 = uniform_estimators(rng, n, 441 * trials_mom)
    moms, plain = mom_trials(pool2, 21, 21, trials_mom)
    _, sd_mom = summarize("median-of-means 21x21", moms)
    _, sd_plain = summarize("plain mean of 441", plain)
    print(f"sd ratio MoM/plain = {sd_mom / sd_plain:.4f}")

    # alt seed for headline median-of-101
    rng2 = random.Random(1276)
    pool_alt = uniform_estimators(rng2, n, 101 * 2000)
    _, med_alt, _ = aggregate_trials(pool_alt, 101, 2000)
    summarize("median of 101 (alt seed)", med_alt)

    print("== robustness: heavy item ==")
    trials_h = 2000
    pool_h = heavy_estimators(rng, n, 101 * trials_h)
    means_h, medians_h, _ = aggregate_trials(pool_h, 101, trials_h)
    summarize("heavy mean of 101", means_h)
    summarize("heavy median of 101", medians_h)

    print("== robustness: biased signs p=0.6 ==")
    trials_b = 1000
    pool_b = biased_estimators(rng, n, 441 * trials_b)
    moms_b, plain_b = mom_trials(pool_b, 21, 21, trials_b)
    summarize("biased MoM 21x21", moms_b)
    summarize("biased plain mean of 441", plain_b)


if __name__ == "__main__":
    main()
