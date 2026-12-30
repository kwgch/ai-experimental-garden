#!/usr/bin/env python3
"""exp529 transfer LxF: conditioning on survival in Galton-Watson branching.

Motif L (selection/conditioning creates apparent effects, exp485) crossed
with motif F (universality prefactor 2/(sigma^2 T), exp111) on branching
processes: critical survival ~2/(sigma^2 T), conditional mean = m^T/survival
(~T/2 at criticality, saturating subcritically, exponential supercritically).
Exact pgf iteration + individual-based simulation cross-check.
"""
import math
import random
import statistics


def extinction_poisson(m, T):
    q = 0.0
    for _ in range(T):
        q = math.exp(m * (q - 1.0))
    return q


def extinction_geometric(m, T):
    # offspring Geometric on {0,1,...}, mean m, var m(1+m); pgf p/(1-(1-p)s)
    p = 1.0 / (1.0 + m)
    q = 0.0
    for _ in range(T):
        q = p / (1.0 - (1.0 - p) * q)
    return q


def poisson_table(m, kmax=40):
    pmf = [math.exp(-m)]
    for k in range(1, kmax):
        pmf.append(pmf[-1] * m / k)
    cdf, s = [], 0.0
    for v in pmf:
        s += v
        cdf.append(s)
    return cdf


def draw_poisson(rng, cdf):
    u = rng.random()
    lo, hi = 0, len(cdf) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if cdf[mid] < u:
            lo = mid + 1
        else:
            hi = mid
    return lo


def simulate_poisson(m, T, trials, seed):
    rng = random.Random(seed)
    cdf = poisson_table(m)
    survivors = []
    for _ in range(trials):
        z = 1
        for _gen in range(T):
            if z == 0:
                break
            z = sum(draw_poisson(rng, cdf) for _ in range(z))
            if z > 20000:  # cap: only m=1.01, negligible mass
                break
        if z > 0:
            survivors.append(z)
    return survivors


def simulate_geometric(T, trials, seed):
    rng = random.Random(seed)
    survivors = []
    log_half = math.log(0.5)
    for _ in range(trials):
        z = 1
        for _gen in range(T):
            if z == 0:
                break
            z = sum(int(math.log(1.0 - rng.random()) / log_half)
                    for _ in range(z))
            if z > 20000:
                break
        if z > 0:
            survivors.append(z)
    return survivors


def report(label, survivors, trials, exact_surv, exact_condmean):
    surv = len(survivors) / trials
    se = math.sqrt(surv * (1 - surv) / trials)
    if survivors:
        mean = statistics.mean(survivors)
        median = statistics.median(survivors)
        mean_se = (statistics.pstdev(survivors) / math.sqrt(len(survivors))
                   if len(survivors) > 1 else float("nan"))
    else:
        mean = median = mean_se = float("nan")
    print(f"{label} trials={trials} surv={surv:.5f} se={se:.5f} "
          f"exact_surv={exact_surv:.5f} cond_mean={mean:.3f} "
          f"cond_mean_se={mean_se:.3f} exact_cond_mean={exact_condmean:.3f} "
          f"cond_median={median} median_over_mean="
          f"{(median / mean if survivors else float('nan')):.3f} "
          f"n_surv={len(survivors)}")
    return surv, mean, median


def main():
    # exact table
    for m, T in [(0.9, 20), (0.9, 50), (0.99, 100), (1.0, 20), (1.0, 100),
                 (1.0, 400), (1.01, 100)]:
        q = extinction_poisson(m, T)
        print(f"exact poisson m={m} T={T} surv={1-q:.6f} "
              f"cond_mean={m**T/(1-q):.4f} uncond_mean={m**T:.4f} "
              f"univ_2_over_T={2/T:.5f} surv_ratio_to_univ={(1-q)/(2/T):.4f}")
    for T in [20, 100, 400]:
        q = extinction_geometric(1.0, T)
        print(f"exact geometric m=1 var=2 T={T} surv={1-q:.6f} "
              f"cond_mean={1/(1-q):.4f} univ_1_over_T={1/T:.5f} "
              f"surv_ratio_to_univ={(1-q)/(1/T):.4f}")

    # simulation cross-checks (parallelism is across exp529/530 processes)
    for m, T, trials, seed in [(0.9, 20, 60000, 5291), (1.0, 100, 60000, 5292),
                               (1.01, 100, 40000, 5293)]:
        q = extinction_poisson(m, T)
        report(f"sim poisson m={m} T={T}",
               simulate_poisson(m, T, trials, seed), trials,
               1 - q, m ** T / (1 - q))
    q = extinction_geometric(1.0, 100)
    report("sim geometric m=1 T=100",
           simulate_geometric(100, 60000, 5294), 60000, 1 - q, 1 / (1 - q))


if __name__ == "__main__":
    main()
