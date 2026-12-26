#!/usr/bin/env python3
"""exp182: BT king cliff at n=401 (Uncertainty172, follow-up of exp168/170).

Predictions 1114-1119 recorded before running.
exp170: king fraction rose with n (s=1.5: 0.355/0.436/0.555 at
n=51/101/201); uniform strengths separated from normal at s=2
(0.511 vs 0.236 at n=201) while cycle rates stayed close.
Alternative: the rise saturates by n=401 (king back near n=201 values)
or the uniform/normal separation closes.
Centre check: n positions, C(n,3) triples; king mean/median separated.
King = reaches everyone within 2 steps in the tournament.
"""
import math, sys
import numpy as np

def king_and_cycle(strengths, rng):
    n = len(strengths)
    d = strengths[:, None] - strengths[None, :]
    prob = 1.0 / (1.0 + np.exp(-d))
    u = rng.random((n, n))
    win = u < prob
    np.fill_diagonal(win, False)
    # enforce antisymmetry: keep upper triangle decisions
    iu = np.triu_indices(n, 1)
    w = np.zeros((n, n), dtype=bool)
    w[iu] = win[iu]
    w[(iu[1], iu[0])] = ~win[iu]
    reach2 = w | ((w.astype(np.int32) @ w.astype(np.int32)) > 0)
    np.fill_diagonal(reach2, True)
    king_frac = float(reach2.all(axis=1).mean())
    outdeg = w.sum(axis=1).astype(float)
    cycles = (n * (n - 1) * (n - 2) / 6
              - float((outdeg * (outdeg - 1) / 2).sum()))
    cycle_rate = cycles / (n * (n - 1) * (n - 2) / 6)
    return king_frac, cycle_rate

def run(n, s, trials, seed, dist="normal"):
    rng = np.random.default_rng(seed)
    kings = np.empty(trials); cycles = np.empty(trials)
    for t in range(trials):
        if dist == "normal":
            strengths = rng.normal(0.0, s, n)
        else:  # uniform, variance matched: width sqrt(12)*s
            half = math.sqrt(3.0) * s
            strengths = rng.uniform(-half, half, n)
        kings[t], cycles[t] = king_and_cycle(strengths, rng)
    se = kings.std(ddof=1) / math.sqrt(trials)
    print(f"n={n} s={s} dist={dist} trials={trials} seed={seed} "
          f"king_mean={kings.mean():.4f} SE={se:.4f} "
          f"king_median={np.median(kings):.4f} king_sd={kings.std():.4f} "
          f"cycle_rate={cycles.mean():.4f}", flush=True)
    return kings, cycles

def main():
    if "--smoke" in sys.argv:
        run(101, 1.5, 10, 1); return
    for i, s in enumerate([1.0, 1.25, 1.5, 1.75, 2.0, 2.5]):
        run(401, s, 200, 20261250 + i)
    run(401, 1.5, 100, 999)                 # alt seed
    run(401, 2.0, 200, 20261260, "uniform") # robustness

if __name__ == "__main__":
    main()
