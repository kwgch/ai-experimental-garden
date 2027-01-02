#!/usr/bin/env python3
"""exp812 (follow-up, transfer B x G): does the jackknife-max separation
survive n -> 1000, other distributions, and resampling rescues?

- n=1000 uniform: mean ratio -> 2, median ratio -> (ln2)^2 if the split
  is the exponential top spacing itself, not a finite-n effect.
- Exp(1): top spacing is Exp(1) (memoryless), true Var(max) = sum 1/k^2.
- Pareto alpha=2: Var(max) diverges; report median gap / median max.
- Bootstrap variance of the max with exact order-statistic weights
  w_k = (k/n)^n - ((k-1)/n)^n (atom at M of 1-(1-1/n)^n ~ 0.632).
- Delete-50 jackknife: exact subset-max distribution via hypergeometric
  weights C(k-1,49)/C(100,50), estimator ((n-d)/d) * Var_subsets.
"""
import math
import random
import statistics


def top_two(gen, n):
    top1 = top2 = float("-inf")
    for _ in range(n):
        x = gen()
        if x > top1:
            top1, top2 = x, top1
        elif x > top2:
            top2 = x
    return top1, top2


def jack_ratio_stats(ratios):
    return (statistics.fmean(ratios), statistics.median(ratios),
            statistics.pstdev(ratios) / math.sqrt(len(ratios)))


def uniform_n(n, reps, seed):
    rng = random.Random(seed)
    tvar = n / ((n + 1) ** 2 * (n + 2))
    ratios = []
    for _ in range(reps):
        m1, m2 = top_two(rng.random, n)
        ratios.append((((n - 1) * (m1 - m2) / n) ** 2) / tvar)
    return jack_ratio_stats(ratios)


def exponential_n(n, reps, seed):
    rng = random.Random(seed)
    tvar = sum(1 / k ** 2 for k in range(1, n + 1))
    ratios = []
    for _ in range(reps):
        m1, m2 = top_two(lambda: rng.expovariate(1.0), n)
        ratios.append((((n - 1) * (m1 - m2) / n) ** 2) / tvar)
    return jack_ratio_stats(ratios)


def pareto_n(n, reps, seed, alpha=2.0):
    rng = random.Random(seed)
    gaps, maxes = [], []
    for _ in range(reps):
        m1, m2 = top_two(lambda: rng.random() ** (-1 / alpha), n)
        gaps.append(m1 - m2)
        maxes.append(m1)
    return statistics.median(gaps), statistics.median(maxes), statistics.fmean(gaps)


def bootstrap_weights(n):
    return [((k / n) ** n - ((k - 1) / n) ** n) for k in range(1, n + 1)]


def bootstrap_var(sorted_xs):
    """Exact bootstrap variance of the max given the sample (sorted asc)."""
    n = len(sorted_xs)
    w = bootstrap_weights(n)
    mu = sum(wi * x for wi, x in zip(w, sorted_xs))
    return sum(wi * (x - mu) ** 2 for wi, x in zip(w, sorted_xs))


def delete_d_var(sorted_xs, d):
    """Exact delete-d jackknife variance of the max over all subsets."""
    n = len(sorted_xs)
    m = n - d
    total = math.comb(n, m)
    probs = []
    for k in range(1, n + 1):  # subset max = x_(k), 1-indexed
        probs.append(math.comb(k - 1, m - 1) / total if k >= m else 0.0)
    mu = sum(p * x for p, x in zip(probs, sorted_xs))
    var_sub = sum(p * (x - mu) ** 2 for p, x in zip(probs, sorted_xs))
    return (d and (n - d) / d) * var_sub


def resampling_n(n, reps, seed):
    rng = random.Random(seed)
    tvar = n / ((n + 1) ** 2 * (n + 2))
    boot, dele = [], []
    for _ in range(reps):
        xs = sorted(rng.random() for _ in range(n))
        boot.append(bootstrap_var(xs) / tvar)
        dele.append(delete_d_var(xs, n // 2) / tvar)
    return jack_ratio_stats(boot), jack_ratio_stats(dele)


def main():
    mean, med, se = uniform_n(1000, 20000, 812)
    print(f"uniform n=1000 reps=20000: ratio mean {mean:.4f} (SE {se:.4f}) median {med:.4f}")
    mean, med, se = exponential_n(100, 100000, 813)
    print(f"Exp(1) n=100 reps=100000: ratio mean {mean:.4f} (SE {se:.4f}) median {med:.4f}")
    gmed, mmed, gmean = pareto_n(100, 100000, 814)
    print(f"Pareto a=2 n=100 reps=100000: median gap {gmed:.3f} median max {mmed:.3f} "
          f"ratio {gmed / mmed:.3f} mean gap {gmean:.3f}")
    (bmean, bmed, bse), (dmean, dmed, dse) = resampling_n(100, 20000, 815)
    print(f"bootstrap n=100 reps=20000: ratio mean {bmean:.4f} (SE {bse:.4f}) median {bmed:.4f} "
          f"mean/median {bmean / bmed:.3f}")
    print(f"delete-50 n=100 reps=20000: ratio mean {dmean:.4f} (SE {dse:.4f}) median {dmed:.4f}")


if __name__ == "__main__":
    main()
