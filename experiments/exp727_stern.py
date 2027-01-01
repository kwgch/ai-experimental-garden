#!/usr/bin/env python3
"""exp727: Stern diatomic series s(n), n=1..2^k-1 exact enumeration.

s(0)=0, s(1)=1, s(2n)=s(n), s(2n+1)=s(n)+s(n+1).
Adjacent pairs (s(n), s(n+1)) are Calkin-Wilf rationals.
Alternative mechanism: lognormal matched to mean/sd of log s.
"""
import math
import statistics


def stern_upto(limit):
    """s[0..limit] inclusive, exact ints."""
    s = [0] * (limit + 1)
    if limit >= 1:
        s[1] = 1
    for n in range(2, limit + 1):
        if n % 2 == 0:
            s[n] = s[n // 2]
        else:
            s[n] = s[n // 2] + s[n // 2 + 1]
    return s


def analyze(k=20):
    n_max = 2 ** k - 1
    s = stern_upto(2 ** (k + 1) - 1)  # extra block for robustness
    v = s[1:n_max + 1]
    logs = [math.log(x) for x in v]
    mean = statistics.mean(v)
    median = statistics.median(v)
    ratios = [s[n + 1] / s[n] for n in range(1, n_max + 1)]
    odd = [s[n] for n in range(1, n_max + 1, 2)]
    block = s[2 ** k:2 ** (k + 1)]
    sv = sorted(v, reverse=True)
    top1 = sum(sv[:len(sv) // 100]) / sum(v)
    # correlation of adjacent logs
    a = logs[:-1]
    b = [math.log(s[n + 1]) for n in range(1, n_max)]
    ma, mb = statistics.mean(a), statistics.mean(b)
    cov = sum((x - ma) * (y - mb) for x, y in zip(a, b)) / len(a)
    corr = cov / (statistics.pstdev(a) * statistics.pstdev(b))
    sdlog = statistics.pstdev(logs)
    return {
        "k": k, "count": len(v), "mean": mean, "median": median,
        "max": max(v), "meanlog_per_k": statistics.mean(logs) / k,
        "sdlog": sdlog, "mean_over_median": mean / median,
        "lognormal_alt_ratio": math.exp(sdlog ** 2 / 2),
        "count_eq1": sum(1 for x in v if x == 1),
        "ratio_mean": statistics.mean(ratios),
        "ratio_median": statistics.median(ratios),
        "p_ratio_gt3": sum(1 for r in ratios if r > 3) / len(ratios),
        "odd_mean_ratio": statistics.mean(odd) / mean,
        "block_mean_ratio": statistics.mean(block) / mean,
        "p_gt_mean": sum(1 for x in v if x > mean) / len(v),
        "top1pct_share": top1, "corr_adj_log": corr,
        "sum_check": sum(v), "sum_formula": (3 ** k - 1) // 2,
    }


if __name__ == "__main__":
    for key, val in analyze(20).items():
        print(f"{key}={val}")
