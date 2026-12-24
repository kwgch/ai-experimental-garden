#!/usr/bin/env python3
"""Independent continued-fraction reproduction; print Markdown results."""

import math
import random
import statistics


def quotients(x, count):
    result = []
    terminated = False
    for _ in range(count):
        if x == 0:
            terminated = True
            result.extend([result[-1]] * (count - len(result)))
            break
        reciprocal = 1 / x
        a = math.floor(reciprocal)
        result.append(a)
        x = reciprocal - a
    return result, terminated


def binary(values):
    p = sum(values) / len(values)
    return p, math.sqrt(p * (1 - p) / len(values))


def mean_se(values):
    return statistics.mean(values), statistics.stdev(values) / math.sqrt(len(values))


def max_bootstrap_se(values):
    # Exact standard deviation under the empirical n-out-of-n bootstrap.
    ordered = sorted(values)
    n = len(ordered)
    weights = []
    previous = 0.0
    for i, value in enumerate(ordered, 1):
        cumulative = (i / n) ** n
        weights.append((value, cumulative - previous))
        previous = cumulative
    mean = math.fsum(value * weight for value, weight in weights)
    return math.sqrt(math.fsum(weight * (value - mean) ** 2 for value, weight in weights))


def sample(seed, n, length, gauss=False):
    rng = random.Random(seed)
    results = []
    terminated = 0
    for _ in range(n):
        u = rng.random()
        if gauss:
            x = 2 ** u - 1
            if x <= 0:
                x = 0.5
        else:
            while u == 0:
                u = rng.random()
            x = u
        a, ended = quotients(x, length)
        results.append(a)
        terminated += ended
    return results, terminated


def main():
    print("## Experiment 058: continued-fraction partial quotients\n")
    print("Python standard library; `random.Random` (MT19937), one uniform per trial, with zero redrawn for uniform inputs. Each seed starts a fresh stream. Gauss-map arithmetic uses binary64; exact zero before the requested length pads with the last quotient. Robustness uses x=2**U−1, substituting 0.5 when x≤0. No extra draws are made for padding.")
    print("\nBinary SE = sqrt(p̂(1−p̂)/n); mean SE = sample SD (ddof=1)/sqrt(n). Median SE is the SD of 100 consecutive batch medians divided by 10 (middle-pair median). Maximum SE is the exact empirical n-out-of-n bootstrap SD; it is unstable for an unbounded heavy tail. The geometric-mean SE uses the delta method on per-trial mean log(a6..a30), preserving within-orbit correlations. The reported difference uses independent-run SEs in quadrature. Heavy-tail sample mean SEs can be unstable.")
    print(f"\nGauss–Kuzmin theory: P(a=k)=log₂(1+1/(k(k+2))), so P(a=1)=log₂(4/3)={math.log2(4/3):.12f}, P(a≥10)=log₂(11/10)={math.log2(11/10):.12f}.")
    data, ended = sample(5801, 200000, 30)
    print(f"\nMain run: seed 5801, n=200000, padded orbits={ended}.")
    print("\n| Event | Probability ± SE |")
    print("|---|---:|")
    for index, threshold in ((0, 1), (1, 1), (4, 1), (19, 1), (19, 10)):
        values = [(a[index] >= threshold if threshold == 10 else a[index] == threshold) for a in data]
        p, se = binary(values)
        operator = "≥" if threshold == 10 else "="
        print(f"| a{index+1}{operator}{threshold} | {p:.7f} ± {se:.7f} |")
    a20 = [a[19] for a in data]
    median = statistics.median(a20)
    medians = [statistics.median(a20[i*2000:(i+1)*2000]) for i in range(100)]
    mean, se = mean_se(a20)
    logs = [sum(math.log(a) for a in row[5:30]) / 25 for row in data]
    logmean, logse = mean_se(logs)
    geo = math.exp(logmean)
    print(f"\na20 median = {median:g} ± {statistics.stdev(medians)/10:.7f}; mean = {mean:.7f} ± {se:.7f}; maximum = {max(a20)} ± {max_bootstrap_se(a20):.7f}.")
    print(f"\nPooled geometric mean a6..a30 = {geo:.7f} ± {geo*logse:.7f}.")
    for seed, n in ((5802, 10000), (5803, 160000)):
        batch, ends = sample(seed, n, 20)
        mean, se = mean_se([a[19] for a in batch])
        print(f"\nGrowth batch: seed {seed}, n={n}, padded orbits={ends}, mean a20 = {mean:.7f} ± {se:.7f}.")
    robust, ends = sample(5804, 200000, 1, gauss=True)
    p_robust, se_robust = binary([a[0] == 1 for a in robust])
    p_main, se_main = binary([a[0] == 1 for a in data])
    print(f"\nRobustness: seed 5804, n=200000, padded orbits={ends}, P(a1=1) = {p_robust:.7f} ± {se_robust:.7f}; main minus robustness = {p_main-p_robust:+.7f} ± {math.hypot(se_main, se_robust):.7f}.")


if __name__ == "__main__":
    main()
