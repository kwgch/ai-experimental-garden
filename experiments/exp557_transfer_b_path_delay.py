#!/usr/bin/env python3
"""exp557 transfer B: mean-tied routes, median/p99 separation."""
import math, random, statistics

def branch_xm(q, alpha, target=10.0, base=5.0):
    bm = (target - (1 - q) * base) / q
    return bm * (alpha - 1) / alpha

def quantile_mixture(q, alpha, p, base=5.0):
    if p <= 1 - q:
        return base
    xm = branch_xm(q, alpha, base=base)
    return xm * (q / (1 - p)) ** (1 / alpha)

def sample_mixture(rng, q, alpha, jitter=False):
    if rng.random() < q:
        xm = branch_xm(q, alpha)
        return xm * rng.random() ** (-1 / alpha)
    return rng.uniform(4, 6) if jitter else 5.0

def emp_quantile(xs, p):
    ys = sorted(xs)
    return ys[min(len(ys) - 1, int(p * len(ys)))]

def main():
    light_p99, light_p999, light_med = 14.9, 14.99, 10.0
    print(f"light mean=10 median={light_med} p99={light_p99} p999={light_p999}")
    best = None
    for alpha in [1.2, 1.5, 1.9, 2.5, 4.0]:
        med = quantile_mixture(0.1, alpha, 0.5)
        p99 = quantile_mixture(0.1, alpha, 0.99)
        p999 = quantile_mixture(0.1, alpha, 0.999)
        print(f"alpha={alpha} xm={branch_xm(0.1,alpha):.4f} median={med:.3f} "
              f"p99={p99:.3f} ratio99={p99/light_p99:.3f} p999={p999:.1f} ratio999={p999/light_p999:.2f}")
        if best is None or p99 > best[1]:
            best = (alpha, p99)
    print(f"max p99 at alpha={best[0]} value={best[1]:.3f}")
    # alternative: pure Pareto mean 10
    xm = 10 * 0.5 / 1.5
    print(f"pure Pareto alpha1.5 xm={xm:.4f} median={xm*2**(1/1.5):.3f} p99={xm*100**(1/1.5):.3f}")
    # MC + jitter robustness
    for label, jitter in [("point", False), ("jitter", True)]:
        rng = random.Random(557)
        xs = [sample_mixture(rng, 0.1, 1.5, jitter) for _ in range(200000)]
        print(f"MC {label}: mean={statistics.fmean(xs):.3f} median={statistics.median(xs):.3f} "
              f"p99={emp_quantile(xs,0.99):.2f} ratio99={emp_quantile(xs,0.99)/light_p99:.3f} "
              f"max={max(xs):.1f} mean/median={statistics.fmean(xs)/statistics.median(xs):.3f}")

if __name__ == "__main__":
    main()
