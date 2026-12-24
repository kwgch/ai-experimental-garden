#!/usr/bin/env python3
"""Independent coupon-collector reproduction; print Markdown results."""

import math
import random
import statistics


def mean_se(values):
    return statistics.mean(values), statistics.stdev(values) / math.sqrt(len(values))


def pair(values):
    m, se = mean_se(values)
    return f"{m:.6f} ± {se:.6f}"


def median_se(values, batches=100):
    size = len(values) // batches
    medians = [statistics.median(values[i * size:(i + 1) * size]) for i in range(batches)]
    return statistics.stdev(medians) / math.sqrt(batches)


def equal(seed, n=40000):
    rng = random.Random(seed)
    totals, maxima, lasts, ratios = [], [], [], []
    logs = [None] + [math.log(k / 100) for k in range(1, 100)]
    for _ in range(n):
        waits = [1]
        for k in range(1, 100):
            waits.append(1 + int(math.log1p(-rng.random()) / logs[k]))
        total = sum(waits)
        totals.append(total)
        maxima.append(max(waits))
        lasts.append(waits[-1])
        ratios.append(waits[-1] / total)
    p = sum(t <= 461 for t in totals) / n
    sd = statistics.stdev(totals)
    # Standard error of sample SD via independent batch estimates.
    size = n // 100
    sd_se = statistics.stdev(statistics.stdev(totals[i*size:(i+1)*size])
                             for i in range(100)) / 10
    return totals, maxima, lasts, ratios, p, sd, sd_se


def direct(seed, n=3000):
    rng = random.Random(seed)
    totals = []
    for _ in range(n):
        seen = set()
        draws = 0
        while len(seen) < 100:
            seen.add(rng.randrange(100))
            draws += 1
        totals.append(draws)
    return totals


def rare(seed, n=40000):
    rng = random.Random(seed)
    totals, last = [], []
    # Poissonization: independent first-arrival times, then conditional count
    # of non-first arrivals before the latest arrival.
    for _ in range(n):
        times = [-math.log1p(-rng.random()) / 0.005]
        times.extend(-math.log1p(-rng.random()) / (0.995 / 99) for _ in range(99))
        last_index = max(range(100), key=times.__getitem__)
        last.append(int(last_index == 0))
        # Conditional on first arrivals, subsequent processes are independent;
        # thinning gives a Poisson with this integrated total rate.
        rate_sum = 0.005 * (times[last_index] - times[0])
        rate_sum += (0.995 / 99) * sum(times[last_index] - t for t in times[1:])
        # Generate Poisson by exponential inter-arrivals.
        count = 0
        elapsed = 0.0
        while True:
            elapsed += -math.log1p(-rng.random())
            if elapsed >= rate_sum:
                break
            count += 1
        totals.append(100 + count)
    return last, totals


def main():
    print("## Experiment 062: coupon collector\n")
    print("Python standard library, `random.Random` (MT19937); independent seeds per run. Mean SE = sample SD (ddof=1)/sqrt(n); binary SE = sqrt(p(1-p)/n). Median and SD SEs use 100 consecutive equal-size batches: SD of the batch estimates divided by sqrt(100); medians average the middle pair. All reported ± values are SEs.")
    mean = sum(100 / k for k in range(1, 101))
    var = sum((1 - k / 100) / (k / 100) ** 2 for k in range(1, 101))
    print(f"\nExact theory: E[T] = 100 H_100 = {mean:.12f}; SD[T] = sqrt(sum_(k=1)^100 (1-k/100)/(k/100)^2) = {math.sqrt(var):.12f}. The independent geometric waits have success probabilities k/100.")
    print("\nEqual-probability runs: per trial draw 99 uniforms, in stage order j=2..100; stage 1 is deterministically 1. Inverse geometric transform uses 1+floor(log(1-U)/log(1-p)).")
    print("\n| Seed | n | mean T ± SE | median T ± SE | sample SD ± SE | P(T≤461) ± SE | max wait mean ± SE | last wait mean ± SE | last/T mean ± SE |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for seed in (6201, 6202):
        t, maximum, last, ratio, p, sd, sd_se = equal(seed)
        print(f"| {seed} | {len(t)} | {pair(t)} | {statistics.median(t):.3f} ± {median_se(t):.6f} | {sd:.6f} ± {sd_se:.6f} | {p:.6f} ± {math.sqrt(p*(1-p)/len(t)):.6f} | {pair(maximum)} | {pair(last)} | {pair(ratio)} |")
    print(f"\nDirect cross-check: seed 6203, 3,000 trials; draw uniform integers using `randrange(100)` until all appear; mean T ± SE = {pair(direct(6203))}.")
    print("\nRare coupon: independent unit-rate Poisson embedding, 100 exponential first-arrival uniforms in type order (rare first); then exponential inter-arrival uniforms for the conditional Poisson number of extra arrivals before the last first arrival, stopping with the first arrival beyond that interval. Total draws = 100 + extras. Independent Poisson streams have rates 0.005 and 0.995/99; their superposition has iid coupon labels with these probabilities, so its arrival order and completion index equal direct sampling. Continuous-time ties have probability zero; exact floating-point ties select the first index.")
    print("\n| Seed | n | P(rare last) ± SE | mean T ± SE |")
    print("|---:|---:|---:|---:|")
    for seed in (6204, 6205):
        last, total = rare(seed)
        p = statistics.mean(last)
        print(f"| {seed} | {len(last)} | {p:.6f} ± {math.sqrt(p*(1-p)/len(last)):.6f} | {pair(total)} |")


if __name__ == "__main__":
    main()
