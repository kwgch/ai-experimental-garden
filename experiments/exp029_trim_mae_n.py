#!/usr/bin/env python3
"""Experiment 029 (follow-up, Uncertainty 34): does the trimmed-mean
collapse crossing move from ~1.6*alpha toward 2*alpha under MAE
(instead of MSE) or at larger n? alpha=0.1, contamination
(1-eps)N(0,1) + eps N(0,100). Alternative mechanism: 1.6*alpha is
intrinsic, so neither change moves the crossing.
"""
import random

EPS_GRID = [0.08, 0.11, 0.14, 0.15, 0.17, 0.20, 0.23, 0.26]


def crossover(xs, ys):
    """First x where y crosses 1 upward, linear interpolation."""
    for i in range(1, len(xs)):
        if ys[i - 1] < 1.0 <= ys[i]:
            t = (1.0 - ys[i - 1]) / (ys[i] - ys[i - 1])
            return xs[i - 1] + t * (xs[i] - xs[i - 1])
    return None


def run(n=101, eps_grid=EPS_GRID, reps=12000, seed=42):
    k = round(0.1 * n)
    rng = random.Random(seed)
    out = {}
    for eps in eps_grid:
        sq_med = sq_trim = ab_med = ab_trim = 0.0
        for _ in range(reps):
            sample = sorted(
                rng.gauss(0.0, 10.0) if rng.random() < eps
                else rng.gauss(0.0, 1.0)
                for _ in range(n))
            median = sample[n // 2]
            core = sample[k:n - k]
            trim = sum(core) / len(core)
            sq_med += median * median
            sq_trim += trim * trim
            ab_med += abs(median)
            ab_trim += abs(trim)
        out[eps] = {"mse_ratio": sq_trim / sq_med,
                    "mae_ratio": ab_trim / ab_med}
    return out


def crossings(result):
    eps = sorted(result)
    return {
        "mse": crossover(eps, [result[e]["mse_ratio"] for e in eps]),
        "mae": crossover(eps, [result[e]["mae_ratio"] for e in eps]),
    }


def main():
    for n, reps in ((101, 12000), (401, 5000)):
        for seed in (42, 1234):
            r = run(n=n, reps=reps, seed=seed)
            c = crossings(r)
            print(f"n={n} seed={seed} crossover mse={c['mse']:.4f} "
                  f"mae={c['mae']:.4f}")
            for eps in EPS_GRID:
                print(f"  eps={eps} mse_ratio {r[eps]['mse_ratio']:.3f} "
                      f"mae_ratio {r[eps]['mae_ratio']:.3f}")


if __name__ == "__main__":
    main()
