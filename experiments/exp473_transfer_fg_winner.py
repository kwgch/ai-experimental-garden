#!/usr/bin/env python3
"""exp473 transfer F x G: winner's curse bias across noise shapes.

Motif G (extreme/max selection) quantitative form E[max noise] carried from
max-degree experiments to candidate selection; motif F (universality) tested
by holding variance=1 while changing distribution shape.
"""
import math
import random
import statistics

def draw(dist, rng):
    if dist == "gauss":
        return rng.gauss(0, 1)
    if dist == "uniform":
        return rng.uniform(-math.sqrt(3), math.sqrt(3))
    if dist == "laplace":
        b = 1 / math.sqrt(2)
        u = rng.random() - 0.5
        return -b * math.copysign(math.log(1 - 2 * abs(u)), u)
    if dist == "t3":  # Student t3 scaled to variance 1 (var of t3 is 3)
        z = rng.gauss(0, 1)
        chi2 = sum(rng.gauss(0, 1) ** 2 for _ in range(3))
        return z / math.sqrt(chi2)  # t3/sqrt(3)
    raise ValueError(dist)

def bias(dist="gauss", n=100, tau=0.0, rho=0.0, trials=4000, seed=473):
    """Return (mean bias, median bias, se, mean remeasure drop)."""
    rng = random.Random(seed)
    biases, drops = [], []
    for _ in range(trials):
        common = rng.gauss(0, 1) if rho else 0.0
        best_obs, best_true = -1e18, 0.0
        for _ in range(n):
            true = rng.gauss(0, tau) if tau else 0.0
            if rho:
                noise = math.sqrt(rho) * common + math.sqrt(1 - rho) * rng.gauss(0, 1)
            else:
                noise = draw(dist, rng)
            obs = true + noise
            if obs > best_obs:
                best_obs, best_true = obs, true
        biases.append(best_obs - best_true)
        drops.append(best_obs - (best_true + rng.gauss(0, 1)))  # fresh remeasure
    m = statistics.mean(biases)
    se = statistics.pstdev(biases) / math.sqrt(trials)
    return m, statistics.median(biases), se, statistics.mean(drops)

def main():
    for dist in ("gauss", "uniform", "laplace", "t3"):
        m, med, se, _ = bias(dist, trials=6000)
        print(f"dist {dist}: bias_mean={m:.3f} median={med:.3f} se={se:.3f}")
    for n in (10, 100, 1000):
        m, med, se, _ = bias("gauss", n=n, trials=4000 if n < 1000 else 2000)
        print(f"gauss n={n}: bias_mean={m:.3f} median={med:.3f} se={se:.3f}")
    for tau in (0.5, 1.0, 2.0):
        m, med, se, drop = bias("gauss", tau=tau, trials=6000)
        print(f"gauss tau={tau}: bias_mean={m:.3f} median={med:.3f} se={se:.3f} remeasure_drop={drop:.3f}")
    m, med, se, _ = bias("gauss", rho=0.5, trials=6000)
    print(f"gauss rho=0.5: bias_mean={m:.3f} median={med:.3f} se={se:.3f}")
    # robustness variant: seed change
    m, med, se, _ = bias("gauss", trials=6000, seed=999)
    print(f"gauss seed999: bias_mean={m:.3f} se={se:.3f}")

if __name__ == "__main__":
    main()
