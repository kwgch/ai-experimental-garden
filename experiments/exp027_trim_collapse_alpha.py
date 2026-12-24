#!/usr/bin/env python3
"""Experiment 027 (follow-up): does the trimmed-mean collapse point
track eps = 2*alpha? Uncertainty 33 from exp025 (alpha~0.1 collapsed
between eps 0.1 and 0.3). n=101, contamination (1-eps)N(0,1)+
eps N(0,100); median and alpha=0.05/0.1/0.2 trimmed means (k=5/10/20)
on the same samples. Metric: MSE ratio trim/median. Alternative
mechanism: collapse at absolute eps~0.3 regardless of alpha, which
predicts alpha=0.2 already collapses at eps=0.3. Robustness variant:
contaminant sd 3 and 30.
"""
import random

N = 101
TRIM_KS = (5, 10, 20)
EPS_GRID = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]


def trim_mean(sorted_sample, k):
    core = sorted_sample[k:len(sorted_sample) - k] if k else sorted_sample
    return sum(core) / len(core)


def estimators(sample):
    s = sorted(sample)
    out = {"median": s[len(s) // 2]}
    for k in TRIM_KS:
        out[f"trim{k}"] = trim_mean(s, k)
    return out


def run(eps_grid=EPS_GRID, reps=12000, seed=42, contam_sd=10.0, n=N):
    rng = random.Random(seed)
    out = {}
    for eps in eps_grid:
        sq = {"median": 0.0, "trim5": 0.0, "trim10": 0.0, "trim20": 0.0}
        for _ in range(reps):
            sample = [
                rng.gauss(0.0, contam_sd) if rng.random() < eps
                else rng.gauss(0.0, 1.0)
                for _ in range(n)
            ]
            est = estimators(sample)
            for k in sq:
                sq[k] += est[k] ** 2
        mse = {k: v / reps for k, v in sq.items()}
        out[eps] = {
            "mse": mse,
            "ratio": {k: mse[k] / mse["median"]
                      for k in ("trim5", "trim10", "trim20")},
        }
    return out


def main():
    results = {seed: run(seed=seed) for seed in (42, 1234)}
    for eps in EPS_GRID:
        cells = []
        for k in ("trim5", "trim10", "trim20"):
            ratios = [results[s][eps]["ratio"][k] for s in (42, 1234)]
            cells.append(f"{k}/median " + "/".join(f"{r:.3f}" for r in ratios))
        med = [results[s][eps]["mse"]["median"] for s in (42, 1234)]
        print(f"eps={eps} medianMSE " + "/".join(f"{m:.4f}" for m in med)
              + " | " + " | ".join(cells))
    for sd in (3.0, 30.0):
        r = run(eps_grid=[0.1, 0.2, 0.3, 0.4], reps=8000, seed=42,
                contam_sd=sd)
        print(f"robustness contam_sd={sd}")
        for eps, row in r.items():
            print(f"  eps={eps} trim10/median {row['ratio']['trim10']:.3f} "
                  f"trim20/median {row['ratio']['trim20']:.3f}")


if __name__ == "__main__":
    main()
