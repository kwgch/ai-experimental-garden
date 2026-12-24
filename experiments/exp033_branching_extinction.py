#!/usr/bin/env python3
"""Experiment 033: Galton-Watson extinction -- does the mean alone
determine it, or does the offspring distribution shape matter?
Exact PGF fixed points + Borel total-progeny law + simulation check.
"""
import math
import random
import statistics


def pgf_poisson(m, s):
    return math.exp(m * (s - 1.0))


def pgf_binary(m, s):
    # Offspring in {0, 2}, P(2) = m/2 (requires m <= 2).
    p2 = m / 2.0
    return (1.0 - p2) + p2 * s * s


def pgf_geometric(m, s):
    # P(K=k) = (1/(1+m)) * (m/(1+m))^k, mean m.
    return 1.0 / (1.0 + m * (1.0 - s))


def extinction(pgf, m):
    """Smallest fixed point in [0,1] by monotone iteration from 0."""
    q = 0.0
    for _ in range(100000):
        nxt = pgf(m, q)
        if abs(nxt - q) < 1e-15:
            return nxt
        q = nxt
    return q


def borel_pmf(m, k):
    """P(total progeny = k) for Poisson(m) offspring, k >= 1."""
    return math.exp((k - 1) * math.log(m * k) - m * k
                    - math.lgamma(k + 1))


def borel_tail(m, k):
    return 1.0 - sum(borel_pmf(m, j) for j in range(1, k + 1))


def borel_median(m):
    cum, k = 0.0, 1
    while cum < 0.5:
        cum += borel_pmf(m, k)
        if cum >= 0.5:
            return k
        k += 1


def simulate_extinction(m, trials, rng, max_gen=200, cap=500):
    # Population cap: extinction from 500 individuals has probability
    # q**500 ~ 0, so capping does not bias the extinction rate.
    extinct = 0
    cond_totals = []
    for _ in range(trials):
        pop, total = 1, 1
        for _gen in range(max_gen):
            if pop == 0 or pop > cap:
                break
            # Sum of pop Poisson(m) = Poisson(m*pop); Knuth for small,
            # normal approx is avoided: use expovariate race via
            # random.gauss only when large would bias -- instead sum
            # in chunks using Poisson via Knuth per chunk mean<=30.
            lam = m * pop
            nxt = 0
            while lam > 0:
                chunk = min(lam, 30.0)
                limit = math.exp(-chunk)
                k, p = 0, 1.0
                while True:
                    p *= rng.random()
                    if p <= limit:
                        break
                    k += 1
                nxt += k
                lam -= chunk
            pop = nxt
            total += pop
        if pop == 0:
            extinct += 1
            cond_totals.append(total)
    return extinct / trials, (statistics.mean(cond_totals)
                               if cond_totals else float("nan"))


def run(seed=42, trials=20000):
    res = {}
    res["q_poisson_1.2"] = extinction(pgf_poisson, 1.2)
    res["q_binary_1.2"] = extinction(pgf_binary, 1.2)
    res["q_geometric_1.2"] = extinction(pgf_geometric, 1.2)
    res["q_poisson_0.8"] = extinction(pgf_poisson, 0.8)
    res["critical_tail_gt100"] = borel_tail(1.0, 100)
    res["critical_median"] = borel_median(1.0)
    res["subcritical_mean"] = 1.0 / (1.0 - 0.8)
    res["subcritical_tail_gt50"] = borel_tail(0.8, 50)
    q = res["q_poisson_1.2"]
    res["cond_mean_dual"] = 1.0 / (1.0 - 1.2 * q)
    rng = random.Random(seed)
    rate, cond = simulate_extinction(1.2, trials, rng)
    res["sim_extinction_1.2"] = rate
    res["sim_extinction_se"] = math.sqrt(rate * (1 - rate) / trials)
    res["sim_cond_mean"] = cond
    # Robustness: second seed, fewer trials.
    rng2 = random.Random(1234)
    rate2, _ = simulate_extinction(1.2, 8000, rng2)
    res["sim_extinction_1.2_seed2"] = rate2
    return res


def main():
    r = run()
    for k, v in r.items():
        print(f"  {k}: {v:.6f}" if isinstance(v, float) else f"  {k}: {v}")


if __name__ == "__main__":
    main()
