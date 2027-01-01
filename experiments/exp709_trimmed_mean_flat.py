#!/usr/bin/env python3
"""exp709 (transfer I x K): trimmed-mean flat optimum under heavy tails.

Motif I (flat optimum, exp691/683) carried to estimator tuning, colliding
with motif K (asymmetry / heavy tails). Asymptotic n*Var derived beforehand
via Winsorized variance /(1-2a)^2 (numeric integration). Simulation checks
finite-n values; mean (a=0) and median are the alternative mechanisms.
"""
import math
import random
import statistics

ALPHAS = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.45]


def trimmed_mean(sorted_x, alpha):
    n = len(sorted_x)
    k = int(alpha * n)
    core = sorted_x[k:n - k] if k else sorted_x
    return sum(core) / len(core)


def draw(rng, dist):
    if dist == "normal":
        return rng.gauss(0, 1)
    if dist == "laplace":  # variance 1
        u = rng.random() - 0.5
        b = 1 / math.sqrt(2)
        return -b * math.copysign(math.log(1 - 2 * abs(u)), u)
    if dist == "t3":
        chi2 = sum(rng.gauss(0, 1) ** 2 for _ in range(3))
        return rng.gauss(0, 1) / math.sqrt(chi2 / 3)
    if dist == "contam":
        return rng.gauss(0, 10) if rng.random() < 0.1 else rng.gauss(0, 1)
    raise ValueError(dist)


def simulate(dist, n=100, reps=20000, seed=709):
    rng = random.Random(seed)
    est = {a: [] for a in ALPHAS}
    med = []
    for _ in range(reps):
        x = sorted(draw(rng, dist) for _ in range(n))
        for a in ALPHAS:
            est[a].append(trimmed_mean(x, a))
        med.append(statistics.median(x))
    out = {}
    for a in ALPHAS:
        v = est[a]
        out[a] = (statistics.mean(v), statistics.median(v),
                  n * statistics.pvariance(v))
    out["median"] = (statistics.mean(med), statistics.median(med),
                     n * statistics.pvariance(med))
    return out


def main():
    results = {}
    for dist in ["normal", "laplace", "t3", "contam"]:
        r = simulate(dist)
        results[dist] = r
        print(f"== {dist} n=100 reps=20000")
        for a in ALPHAS + ["median"]:
            mean, median, nvar = r[a]
            print(f"  a={a}: est_mean={mean:+.4f} est_median={median:+.4f} "
                  f"nVar={nvar:.4f}")
    # flatness / universality summaries
    cont = [results["contam"][a][2] for a in [0.05, 0.10, 0.15, 0.20, 0.25]]
    print(f"contam flatness max/min a0.05-0.25 = {max(cont)/min(cont):.4f}")
    for dist, r in results.items():
        best = min(r[a][2] for a in ALPHAS)
        print(f"{dist}: best_grid_nVar={best:.4f} "
              f"a0.15_ratio={r[0.15][2]/best:.4f}")
    r20 = simulate("contam", n=20, reps=20000, seed=720)
    print(f"robust n=20 contam a0.10 nVar={r20[0.10][2]:.4f} "
          f"a0 nVar={r20[0.0][2]:.4f} median nVar={r20['median'][2]:.4f}")


if __name__ == "__main__":
    main()
