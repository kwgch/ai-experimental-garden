#!/usr/bin/env python3
"""exp497 transfer B: summary separation in path choice.

Path A: Pareto(alpha, xm=(alpha-1)/alpha), mean 1.
Path B: Erlang(k, rate=k), mean 1 (k hops).
Analytic quantiles + Monte Carlo + finite-sample choosers.
"""
import math
import random
import statistics


def pareto_q(p, alpha):
    xm = (alpha - 1.0) / alpha
    return xm * (1.0 - p) ** (-1.0 / alpha)


def erlang_cdf(x, k, rate):
    t = rate * x
    s = sum(t ** j / math.factorial(j) for j in range(k))
    return 1.0 - math.exp(-t) * s


def erlang_q(p, k, rate=None):
    if rate is None:
        rate = k
    lo, hi = 0.0, 20.0
    for _ in range(90):
        m = (lo + hi) / 2
        if erlang_cdf(m, k, rate) < p:
            lo = m
        else:
            hi = m
    return (lo + hi) / 2


def lognormal_q(p, sigma):
    # mean 1: mu = -sigma^2/2 ; use Acklam-free bisection on erf
    mu = -sigma * sigma / 2
    lo, hi = -10.0, 10.0
    for _ in range(90):
        m = (lo + hi) / 2
        cdf = 0.5 * (1 + math.erf(m / math.sqrt(2)))
        if cdf < p:
            lo = m
        else:
            hi = m
    return math.exp(mu + sigma * (lo + hi) / 2)


def crossover(alpha=1.5, k=10):
    lo, hi = 0.5, 0.999
    for _ in range(60):
        m = (lo + hi) / 2
        if pareto_q(m, alpha) < erlang_q(m, k):
            lo = m
        else:
            hi = m
    return (lo + hi) / 2


def sample_pareto(rng, alpha, n):
    xm = (alpha - 1.0) / alpha
    inv = -1.0 / alpha
    return [xm * rng.random() ** inv for _ in range(n)]


def sample_erlang(rng, k, n):
    # sum of k Exp(rate=k) via -ln(prod U)/k
    return [rng.gammavariate(k, 1.0 / k) for _ in range(n)]


def quantile(sorted_xs, p):
    i = min(len(sorted_xs) - 1, int(p * len(sorted_xs)))
    return sorted_xs[i]


def main():
    rng = random.Random(497)
    print("== analytic quantiles (mean=1 both) ==")
    for alpha in (1.1, 1.2, 1.5, 2.0, 2.5, 4.0):
        print(f"alpha={alpha} q50={pareto_q(.5,alpha):.4f} q90={pareto_q(.9,alpha):.4f} "
              f"q99={pareto_q(.99,alpha):.4f} ratio99_vs_E10={pareto_q(.99,alpha)/erlang_q(.99,10):.3f}")
    for k in (1, 2, 10, 100):
        print(f"Erlang k={k} q50={erlang_q(.5,k):.4f} q99={erlang_q(.99,k):.4f} "
              f"ratio99_P1.5={pareto_q(.99,1.5)/erlang_q(.99,k):.3f}")
    print(f"deterministic B ratio99={pareto_q(.99,1.5):.4f}")
    print(f"lognormal sigma=1 q50={lognormal_q(.5,1.0):.4f} q99={lognormal_q(.99,1.0):.4f} "
          f"ratio99={lognormal_q(.99,1.0)/erlang_q(.99,10):.3f}")
    print(f"crossover percentile alpha=1.5 vs E10: {100*crossover():.2f}")
    print(f"q50 ratio={pareto_q(.5,1.5)/erlang_q(.5,10):.4f} q99 ratio={pareto_q(.99,1.5)/erlang_q(.99,10):.4f}")

    print("== Monte Carlo 400k ==")
    a = sorted(sample_pareto(rng, 1.5, 400_000))
    b = sorted(sample_erlang(rng, 10, 400_000))
    for p in (0.5, 0.9, 0.99, 0.999):
        print(f"p={p} A_mc={quantile(a,p):.4f} (analytic {pareto_q(p,1.5):.4f}) "
              f"B_mc={quantile(b,p):.4f} (analytic {erlang_q(p,10):.4f}) ratio={quantile(a,p)/quantile(b,p):.3f}")
    print(f"MC means (heavy tail: mean unstable) A={statistics.fmean(a):.4f} B={statistics.fmean(b):.4f} "
          f"medians A={statistics.median(a):.4f} B={statistics.median(b):.4f}")

    print("== finite-sample choosers n=100, 4000 trials ==")
    trials = 4000
    pick_a_mean = pick_b_p99 = pick_a_median = 0
    for _ in range(trials):
        sa = sample_pareto(rng, 1.5, 100)
        sb = sample_erlang(rng, 10, 100)
        if statistics.fmean(sa) < statistics.fmean(sb):
            pick_a_mean += 1
        if sorted(sa)[98] > sorted(sb)[98]:
            pick_b_p99 += 1
        if statistics.median(sa) < statistics.median(sb):
            pick_a_median += 1
    print(f"P(choose A by sample mean)={pick_a_mean/trials:.3f}")
    print(f"P(choose B by sample p99)={pick_b_p99/trials:.3f}")
    print(f"P(choose A by sample median)={pick_a_median/trials:.3f}")


if __name__ == "__main__":
    main()
