#!/usr/bin/env python3
"""exp474 follow-up: heterogeneous noise variance hijacks selection;
z-score selection and shrinkage as rescues; multiple-comparison cliff."""
import math
import random
import statistics

def hetero(tau=0.0, trials=6000, seed=474):
    """50 candidates sigma=2 vs 50 sigma=0.5. Raw vs z selection."""
    rng = random.Random(seed)
    raw_high = z_high = 0
    raw_true, z_true = [], []
    for _ in range(trials):
        cands = []
        for i in range(100):
            sigma = 2.0 if i < 50 else 0.5
            true = rng.gauss(0, tau) if tau else 0.0
            obs = true + rng.gauss(0, sigma)
            cands.append((obs, obs / sigma, true, i < 50))
        r = max(cands, key=lambda c: c[0])
        z = max(cands, key=lambda c: c[1])
        raw_high += r[3]; z_high += z[3]
        raw_true.append(r[2]); z_true.append(z[2])
    return (raw_high / trials, z_high / trials,
            statistics.mean(raw_true), statistics.mean(z_true))

def shrinkage(trials=6000, seed=475):
    """tau=sigma=1, n=100: MSE of raw winner obs vs 0.5*obs as true estimate."""
    rng = random.Random(seed)
    raw_mse = shr_mse = 0.0
    for _ in range(trials):
        best_obs, best_true = -1e18, 0.0
        for _ in range(100):
            true = rng.gauss(0, 1)
            obs = true + rng.gauss(0, 1)
            if obs > best_obs:
                best_obs, best_true = obs, true
        raw_mse += (best_obs - best_true) ** 2
        shr_mse += (0.5 * best_obs - best_true) ** 2
    return raw_mse / trials, shr_mse / trials

def false_positive(threshold, n=100, trials=6000, seed=476):
    rng = random.Random(seed)
    hits = sum(any(rng.gauss(0, 1) > threshold for _ in range(n))
               for _ in range(trials))
    return hits / trials

def main():
    for tau in (0.0, 1.0):
        rh, zh, rt, zt = hetero(tau=tau)
        print(f"hetero tau={tau}: raw_high_win={rh:.3f} z_high_win={zh:.3f} "
              f"raw_true_mean={rt:.3f} z_true_mean={zt:.3f}")
    raw, shr = shrinkage()
    print(f"shrinkage: raw_mse={raw:.3f} shrunk_mse={shr:.3f} ratio={shr/raw:.3f}")
    for thr in (1.645, 3.29):
        print(f"false_positive thr={thr}: p_any={false_positive(thr):.3f}")
    # robustness: seed change
    rh, zh, rt, zt = hetero(tau=1.0, seed=999)
    print(f"hetero tau=1 seed999: raw_high_win={rh:.3f} z_true_mean={zt:.3f} raw_true_mean={rt:.3f}")

if __name__ == "__main__":
    main()
