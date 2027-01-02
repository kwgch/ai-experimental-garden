#!/usr/bin/env python3
"""exp846: Ulam scaling follow-up.

Same generation to 100000, read at cutoffs 1e3/1e4/1e5: does density
stabilize, does the median gap freeze while the max gap grows?
Plus residue shares mod 5 (hidden periodic structure?), gap lag-1
correlation and conditional means, and tail concentration.
"""
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp845_ulam import gap_stats, generate  # noqa: E402


def scaling(values, cutoffs=(1000, 10000, 100000)):
    rows = {}
    for c in cutoffs:
        sub = [v for v in values if v <= c]
        st = gap_stats(sub)
        rows[c] = {
            "count": st["count"],
            "density": st["count"] / c,
            "mean_gap": st["mean_gap"],
            "median_gap": st["median_gap"],
            "max_gap": st["max_gap"],
            "frac_gap_le2": st["frac_gap_le2"],
        }
    return rows


def extra(values):
    gaps = [b - a for a, b in zip(values, values[1:])]
    shares = [sum(1 for v in values if v % 5 == r) / len(values)
              for r in range(5)]
    mean = statistics.fmean(gaps)
    num = sum((a - mean) * (b - mean) for a, b in zip(gaps, gaps[1:]))
    den = sum((g - mean) ** 2 for g in gaps)
    after_small = [b for a, b in zip(gaps, gaps[1:]) if a <= 2]
    after_big = [b for a, b in zip(gaps, gaps[1:]) if a >= 20]
    top1 = sorted(gaps, reverse=True)[:max(1, len(gaps) // 100)]
    return {
        "mod5_shares": shares,
        "mod5_ratio": max(shares) / min(shares),
        "lag1": num / den,
        "after_small_mean": statistics.fmean(after_small),
        "after_big_mean": statistics.fmean(after_big),
        "frac_gap_gt50": sum(1 for g in gaps if g > 50) / len(gaps),
        "top1_span_share": sum(top1) / sum(gaps),
    }


def main():
    values = generate(100000)
    rows = scaling(values)
    for c, r in rows.items():
        print(f"cutoff={c} count={r['count']} density={r['density']:.6f} "
              f"mean_gap={r['mean_gap']:.4f} median_gap={r['median_gap']} "
              f"max_gap={r['max_gap']} frac<=2={r['frac_gap_le2']:.4f}")
    print(f"density_ratio_1e5/1e4={rows[100000]['density']/rows[10000]['density']:.4f} "
          f"max_ratio={rows[100000]['max_gap']/rows[10000]['max_gap']:.4f}")
    ex = extra(values)
    print("mod5_shares=" + ",".join(f"{s:.4f}" for s in ex["mod5_shares"]) +
          f" ratio={ex['mod5_ratio']:.4f}")
    print(f"lag1={ex['lag1']:.4f} after_small_mean={ex['after_small_mean']:.4f} "
          f"after_big_mean={ex['after_big_mean']:.4f} "
          f"ratio={ex['after_small_mean']/ex['after_big_mean']:.4f}")
    print(f"frac_gap>50={ex['frac_gap_gt50']:.5f} "
          f"top1_span_share={ex['top1_span_share']:.4f}")


if __name__ == "__main__":
    main()
