#!/usr/bin/env python3
"""exp558: p99 separation gated by branch mass q vs 1-p."""
import random, statistics
from exp557_transfer_b_path_delay import quantile_mixture, branch_xm, sample_mixture, emp_quantile

def main():
    for alpha in [1.5, 2.5]:
        for q in [0.001, 0.005, 0.01, 0.011, 0.02, 0.05, 0.1, 0.2]:
            p99 = quantile_mixture(q, alpha, 0.99)
            p999 = quantile_mixture(q, alpha, 0.999)
            print(f"alpha={alpha} q={q} xm={branch_xm(q,alpha):.3f} p99={p99:.3f} p999={p999:.2f}")
    rng = random.Random(558)
    for q in [0.005, 0.02]:
        xs = [sample_mixture(rng, q, 1.5) for _ in range(200000)]
        print(f"MC q={q}: mean={statistics.fmean(xs):.3f} median={statistics.median(xs):.3f} "
              f"p99={emp_quantile(xs,0.99):.2f} p999={emp_quantile(xs,0.999):.2f}")

if __name__ == "__main__":
    main()
