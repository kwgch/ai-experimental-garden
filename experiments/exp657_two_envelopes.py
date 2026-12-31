#!/usr/bin/env python3
"""exp657: Two envelopes. Pair (X, ratio*X), X=ratio^K.
Uniform K: interior conditional switch gain/a = +0.25 (ratio 2)
yet unconditional mean gain = 0. Geometric prior flips sign at r=1/2.
"""
import math
import random
import statistics


def exact_uniform(M=10, ratio=2):
    gains = []
    for K in range(M + 1):
        X = ratio ** K
        gains.append((X, 1 / (2 * (M + 1))))
        gains.append((-X, 1 / (2 * (M + 1))))
    mean = sum(g * p for g, p in gains)
    sd = math.sqrt(sum(g * g * p for g, p in gains))
    return {"mean": mean, "sd": sd, "p_win": 0.5,
            "p_max_edge": 1 / (2 * (M + 1))}


def cond_gain_ratio_geometric(r, ratio=2):
    # posterior P(seen is smaller) = r/(1+r) for ratio 2
    p_small = r / (1 + r)
    return p_small * (ratio - 1) + (1 - p_small) * (1 / ratio - 1)


def sim_uniform(M=10, ratio=2, reps=400000, seed=657):
    rng = random.Random(seed)
    gains, interior_ratios = [], []
    wins = max_edge = 0
    max_a = ratio ** (M + 1)
    for _ in range(reps):
        K = rng.randrange(M + 1)
        X = ratio ** K
        seen_small = rng.random() < 0.5
        a = X if seen_small else ratio * X
        gain = (ratio * X - X) if seen_small else (X - ratio * X)
        gains.append(gain)
        if gain > 0:
            wins += 1
        if a == max_a:
            max_edge += 1
        elif a > 1:  # interior: 1 < a < max_a
            interior_ratios.append(gain / a)
    return {"mean": statistics.fmean(gains), "sd": statistics.pstdev(gains),
            "median": statistics.median(gains), "p_win": wins / reps,
            "p_max_edge": max_edge / reps,
            "interior_gain_ratio": statistics.fmean(interior_ratios),
            "interior_n": len(interior_ratios)}


def sim_geometric(r, reps=400000, seed=658):
    rng = random.Random(seed)
    ratios = []
    log_r = math.log(r)
    for _ in range(reps):
        K = int(math.log(1 - rng.random()) / log_r)
        seen_small = rng.random() < 0.5
        if seen_small:
            if K >= 1:  # a=2^K >= 2: interior
                ratios.append(1.0)  # gain/a = +1
        else:
            ratios.append(-0.5)  # a=2^(K+1) >= 2 always interior-or-edge; gain/a=-1/2
    return statistics.fmean(ratios), len(ratios)


def main():
    print("exact uniform M10:", exact_uniform())
    print("sim uniform M10 ratio2:", sim_uniform(), flush=True)
    for r in (0.4, 0.6):
        print(f"geometric r={r}: sim cond gain/a={sim_geometric(r)} "
              f"exact={cond_gain_ratio_geometric(r):.6f}", flush=True)
    print("fixed pair (1,2): gain/a = +1 if a=1, -0.5 if a=2 (exact)")
    print("sim uniform M7 ratio3:", sim_uniform(M=7, ratio=3, seed=659), flush=True)


if __name__ == "__main__":
    main()
