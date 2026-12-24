#!/usr/bin/env python3
"""Independent length-biased waiting-time simulation."""

import math
import random


KINDS = ("deterministic", "exponential", "lognormal_1.0", "lognormal_1.5", "twopoint")


def simulate(kind, count, seed):
    rng = random.Random(seed)
    waits = []
    for _ in range(count):
        if kind == "deterministic":
            headway = 10.0
        elif kind == "exponential":
            headway = rng.gammavariate(2.0, 10.0)
        elif kind.startswith("lognormal_"):
            sigma = float(kind.split("_")[1])
            headway = rng.lognormvariate(math.log(10.0) + sigma * sigma / 2, sigma)
        elif kind == "twopoint":
            headway = 19.0 if rng.random() < 0.95 else 1.0
        else:
            raise ValueError(kind)
        waits.append(rng.random() * headway)
    return waits


def summary(values):
    n = len(values)
    mean = math.fsum(values) / n
    squared = [(value - mean) ** 2 for value in values]
    variance = math.fsum(squared) / (n - 1)
    sd = math.sqrt(variance)
    fourth = math.fsum(value * value for value in squared) / n
    sd_se = math.sqrt(max(0.0, (fourth - (n - 3) / (n - 1) * variance**2) / n)) / (2 * sd)
    values.sort()

    def quantile(p):
        index = (n - 1) * p
        lower = math.floor(index)
        weight = index - lower
        return values[lower] * (1 - weight) + values[min(lower + 1, n - 1)] * weight

    delta = 0.5 / math.sqrt(n)
    median = quantile(0.5)
    median_se = (quantile(0.5 + delta) - quantile(0.5 - delta)) / 2
    probability = sum(value > 10 for value in values) / n
    return mean, sd / math.sqrt(n), sd, sd_se, median, median_se, probability, math.sqrt(probability * (1 - probability) / n)


def main():
    print("## Experiment 071: Inspection paradox")
    print()
    print("Python standard library random.Random (MT19937); primary seeds 71001–71005 and independent repeat seeds 71101–71105 in the order shown. Per wait, first sample the length-biased headway, then one random() for U. Deterministic uses no headway draws; exponential uses gammavariate(2, 10); lognormal uses lognormvariate(log(10)+sigma²/2, sigma); twopoint uses one random() < 0.95 for headway 19, otherwise 1. Gamma and normal generators may consume a variable number of uniforms through rejection. random() is uniform on [0,1); W = U H_lb.")
    print()
    print("Primary n=1,000,000; independent repeat n=200,000. SD uses ddof=1. Median is the average of the two central order statistics. Mean SE is sample SD/sqrt(n); probability SE is sqrt(p(1-p)/n). SD SE uses the fourth-central-moment delta-method estimate sqrt((m4 - (n-3)/(n-1)*s^4)/n)/(2s). Median SE is half the distance between linearly interpolated empirical quantiles at 0.5 ± 0.5/sqrt(n), a local asymptotic spacing estimate. All SEs are estimates; strict W > 10 is used.")
    print()
    print("Theoretical E[W] = E[H²]/(2 E[H]): 5 for deterministic, 10 for exponential, 5 exp(sigma²) for lognormal, and (1²+19²)/40 for twopoint.")
    print()
    print("| kind | seed | mean (SE) | SD (SE) | median (SE) | P(W>10) (SE) | exact mean | repeat seed | repeat mean (SE) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    theoretical = (5.0, 10.0, 5 * math.exp(1), 5 * math.exp(2.25), 9.05)
    for index, (kind, exact) in enumerate(zip(KINDS, theoretical), 1):
        primary = summary(simulate(kind, 1_000_000, 71000 + index))
        repeat = summary(simulate(kind, 200_000, 71100 + index))
        mean, mean_se, sd, sd_se, median, median_se, prob, prob_se = primary
        print(f"| {kind} | {71000 + index} | {mean:.6f} ({mean_se:.6f}) | {sd:.6f} ({sd_se:.6f}) | {median:.6f} ({median_se:.6f}) | {prob:.6f} ({prob_se:.6f}) | {exact:.9f} | {71100 + index} | {repeat[0]:.6f} ({repeat[1]:.6f}) |")


if __name__ == "__main__":
    main()
