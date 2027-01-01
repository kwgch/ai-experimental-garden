#!/usr/bin/env python3
"""Follow-up to exp771: where the Chapman rescue fails.

Individual-based sims: heterogeneity (same p_i both rounds), trap response,
open population turnover. Exact n-sweep. Log-normal CI coverage.
"""
import math
import random
import statistics

from exp771_capture_recapture import hyper_pmf, dist_stats, petersen, chapman


def sim_scenario(kind, reps=60000, seed=772, N=1000):
    rng = random.Random(seed)
    pets, chas = [], []
    for _ in range(reps):
        n1_override = None
        if kind == "heterogeneity":
            ps = [0.05] * (N // 2) + [0.15] * (N - N // 2)
            first = [rng.random() < p for p in ps]
            second = [rng.random() < p for p in ps]
        elif kind in ("trap_happy", "trap_shy"):
            pr = 0.2 if kind == "trap_happy" else 0.05
            first = [rng.random() < 0.1 for _ in range(N)]
            second = [rng.random() < (pr if f else 0.1) for f in first]
        elif kind == "turnover":
            released = [rng.random() < 0.1 for _ in range(N)]
            n1_override = sum(released)  # estimator uses released count
            # 20% die (marked or not), replaced by unmarked newborns
            first = [f and rng.random() >= 0.2 for f in released]
            second = [rng.random() < 0.1 for _ in range(N)]
        else:
            raise ValueError(kind)
        n1, n2 = (n1_override or sum(first)), sum(second)
        m = sum(1 for a, b in zip(first, second) if a and b)
        if m > 0 and n1 > 0:
            pets.append(petersen(n1, n2, m))
            chas.append(chapman(n1, n2, m))
    def summ(v):
        return (statistics.median(v), statistics.mean(v),
                statistics.stdev(v) / math.sqrt(len(v)))
    return summ(pets), summ(chas), len(pets)


def ci_coverage(N, n1, n2, reps=60000, seed=773):
    """Log-normal 95% CI around Chapman, var(log) ~ 1/m - 1/n1 - 1/n2."""
    rng = random.Random(seed)
    pop = [1] * n1 + [0] * (N - n1)
    hit = tot = 0
    for _ in range(reps):
        m = sum(rng.sample(pop, n2))
        if m == 0:
            continue
        est = chapman(n1, n2, m)
        var_log = max(1.0 / m - 1.0 / n1 - 1.0 / n2, 1e-9)
        half = 1.96 * math.sqrt(var_log)
        tot += 1
        if est * math.exp(-half) <= N <= est * math.exp(half):
            hit += 1
    return hit / tot, tot


def main():
    for kind in ["heterogeneity", "trap_happy", "trap_shy", "turnover"]:
        (pmed, pmean, pse), (cmed, cmean, cse), k = sim_scenario(kind)
        print(f"{kind}: reps_used={k} Petersen median={pmed:.1f} "
              f"mean={pmean:.1f}(SE{pse:.1f}) Chapman median={cmed:.1f} "
              f"mean={cmean:.1f}(SE{cse:.1f})")
    for n in [50, 200]:
        pmf = hyper_pmf(1000, n, n)
        pet = dist_stats(pmf, petersen, n, n)
        cha = dist_stats(pmf, chapman, n, n, condition_positive=False)
        print(f"n={n}: Petersen cond mean={pet['mean']:.2f} "
              f"median={pet['median']:.2f} P(m=0)={pmf.get(0,0):.5f} "
              f"Chapman mean={cha['mean']:.2f} median={cha['median']:.2f}")
    for n in [100, 30]:
        cov, tot = ci_coverage(1000, n, n)
        print(f"CI coverage n={n}: {cov:.4f} (cond reps {tot})")


if __name__ == "__main__":
    main()
