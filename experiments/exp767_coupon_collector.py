#!/usr/bin/env python3
"""exp767: coupon collector, n=100 uniform.

Stage decomposition: with k types remaining, wait ~ Geometric(p=k/n),
independent across stages. Headline quantities: mean/median split,
variance share of the last stage vs its mean share, correlation of the
last stage with the total, P(last stage > T/2), P(last stage is the
longest stage). Alternative mechanism: one type at half probability
(Poissonization / exponential clocks, total rate 1, so E[T] matches the
discrete mean). Robustness: n=1000 analytic scaling.
"""
import math
import random
import statistics


def harmonic(n):
    return sum(1.0 / k for k in range(1, n + 1))


def mean_time(n):
    return n * harmonic(n)


def var_time(n):
    return sum((1.0 - k / n) / (k / n) ** 2 for k in range(1, n + 1))


def last_var_share(n):
    return (1.0 - 1.0 / n) * n * n / var_time(n)


def geom(rng, p):
    if p >= 1.0:
        return 1
    return int(math.log(1.0 - rng.random()) / math.log(1.0 - p)) + 1


def simulate(n=100, reps=200000, seed=767):
    rng = random.Random(seed)
    totals, lasts = [], []
    last_is_max = 0
    last_over_half = 0
    for _ in range(reps):
        stages = [geom(rng, k / n) for k in range(n, 0, -1)]
        total = sum(stages)
        last = stages[-1]
        totals.append(total)
        lasts.append(last)
        if last == max(stages):
            last_is_max += 1
        if last > total / 2:
            last_over_half += 1
    mean = statistics.fmean(totals)
    median = statistics.median(totals)
    sd = statistics.pstdev(totals)
    var_last = statistics.pvariance(lasts)
    mean_last = statistics.fmean(lasts)
    cov = statistics.fmean([(t - mean) * (l - mean_last)
                            for t, l in zip(totals, lasts)])
    corr = cov / (sd * math.sqrt(var_last))
    return {
        "mean": mean, "median": median, "sd": sd,
        "se_mean": sd / math.sqrt(reps),
        "var_share_last_emp": var_last / statistics.pvariance(totals),
        "mean_share_last": statistics.fmean(lasts) / mean,
        "median_last": statistics.median(lasts),
        "p_le_461": sum(1 for t in totals if t <= 461) / reps,
        "p_le_519": sum(1 for t in totals if t <= 519) / reps,
        "corr_last_total": corr,
        "p_last_over_half": last_over_half / reps,
        "p_last_is_max": last_is_max / reps,
    }


def max_of_iid_exp(rng, rate, m):
    # inverse CDF of max of m iid Exp(rate)
    return -math.log(1.0 - rng.random() ** (1.0 / m)) / rate


def rare_half(reps=100000, seed=768):
    """One type p=0.005, other 99 share 0.995. Exponential clocks."""
    rng = random.Random(seed)
    a = 0.995 / 99
    vals = []
    for _ in range(reps):
        rare = rng.expovariate(0.005)
        others = max_of_iid_exp(rng, a, 99)
        vals.append(max(rare, others))
    return statistics.fmean(vals), statistics.median(vals)


def main():
    n = 100
    print(f"analytic n=100 mean={mean_time(n):.2f} sd={math.sqrt(var_time(n)):.2f} "
          f"last_var_share={last_var_share(n):.4f} last_mean_share={n/mean_time(n):.4f}")
    r = simulate()
    for k, v in r.items():
        print(f"sim {k}={v:.4f}")
    m, med = rare_half()
    print(f"rare_half mean={m:.2f} median={med:.2f} ratio_to_uniform={m/mean_time(100):.4f}")
    n = 1000
    print(f"analytic n=1000 mean={mean_time(n):.1f} sd={math.sqrt(var_time(n)):.1f} "
          f"sd/n={math.sqrt(var_time(n))/n:.4f} last_var_share={last_var_share(n):.4f}")


if __name__ == "__main__":
    main()
