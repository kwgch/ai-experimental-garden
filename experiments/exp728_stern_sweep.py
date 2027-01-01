#!/usr/bin/env python3
"""exp728: Stern series k-sweep (follow-up of exp727).

Tracks meanlog/k (Lyapunov approach), sdlog/sqrtk, adjacent-ratio
mean and tail P(ratio>t), mean/median, max/mean, odd/even means.
"""
import math
import statistics

from exp727_stern import stern_upto


def sweep(ks=(10, 14, 18, 22)):
    rows = {}
    s = stern_upto(2 ** max(ks) - 1)
    for k in ks:
        n_max = 2 ** k - 1
        v = s[1:n_max + 1]
        logs = [math.log(x) for x in v]
        ratios = [s[n + 1] / s[n] for n in range(1, n_max)] if k < max(ks) else \
            [s[n + 1] / s[n] for n in range(1, n_max)]
        mean = statistics.mean(v)
        odd = [s[n] for n in range(1, n_max + 1, 2)]
        even = [s[n] for n in range(2, n_max + 1, 2)]
        rows[k] = {
            "mean": mean, "median": statistics.median(v), "max": max(v),
            "meanlog_per_k": statistics.mean(logs) / k,
            "sdlog_per_sqrtk": statistics.pstdev(logs) / math.sqrt(k),
            "ratio_mean": statistics.mean(ratios),
            "p_ratio_gt2": sum(1 for r in ratios if r > 2) / len(ratios),
            "p_ratio_gt3": sum(1 for r in ratios if r > 3) / len(ratios),
            "p_ratio_gt5": sum(1 for r in ratios if r > 5) / len(ratios),
            "p_ratio_gt10": sum(1 for r in ratios if r > 10) / len(ratios),
            "mean_over_median": mean / statistics.median(v),
            "max_over_mean": max(v) / mean,
            "odd_over_even": statistics.mean(odd) / statistics.mean(even),
        }
    return rows


if __name__ == "__main__":
    for k, row in sweep().items():
        print(f"k={k} " + " ".join(f"{a}={b:.6g}" for a, b in row.items()))
