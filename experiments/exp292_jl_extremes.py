#!/usr/bin/env python3
"""Experiment 292 (follow-up of 289 / Uncertainty291): JL extremes vs n.

Squared-distance ratio of a pair is chi2_k/k. Extremes over M=n(n-1)/2
pairs, all-pairs success at eps=0.5, outside rate p(k), point-norm
alternative mechanism, eps=0.25 robustness.
Scale via env EXP292_SCALE for smoke runs.
"""
import math
import os
import statistics

import numpy as np


def pair_stats(rng, n, k, reps, eps=0.5):
    """Max/min/success over all pairs; also max point-norm ratio."""
    maxs, mins, norm_maxs = [], [], []
    successes = 0
    outside = 0
    total_pairs = 0
    iu = np.triu_indices(n, 1)
    for _ in range(reps):
        Y = rng.standard_normal((n, k)) / math.sqrt(k)
        g = (Y * Y).sum(axis=1)
        d2 = g[:, None] + g[None, :] - 2.0 * (Y @ Y.T)
        r = d2[iu] / 2.0
        maxs.append(float(r.max()))
        mins.append(float(r.min()))
        norm_maxs.append(float(g.max()))
        outside += int(((r < 1 - eps) | (r > 1 + eps)).sum())
        total_pairs += len(r)
        if r.min() >= 1 - eps and r.max() <= 1 + eps:
            successes += 1
    return {
        "max_mean": statistics.fmean(maxs),
        "max_sd": statistics.pstdev(maxs),
        "min_mean": statistics.fmean(mins),
        "min_sd": statistics.pstdev(mins),
        "norm_max_mean": statistics.fmean(norm_maxs),
        "success": successes / reps,
        "outside": outside / total_pairs,
        "pairs": total_pairs // reps,
        "maxs": maxs,
        "norm_maxs": norm_maxs,
    }


def corr(xs, ys):
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = math.sqrt(sum((x - mx) ** 2 for x in xs) *
                    sum((y - my) ** 2 for y in ys))
    return num / den if den else 0.0


def main():
    scale = float(os.environ.get("EXP292_SCALE", "1"))
    reps = max(4, int(200 * scale))
    print(f"scale={scale} reps={reps}")
    rng = np.random.default_rng(29201)
    for n in (32, 128, 512):
        r = pair_stats(rng, n, 32, reps if n < 512 else max(4, reps // 2))
        print(f"k=32 n={n} pairs={r['pairs']} max_mean={r['max_mean']:.4f} "
              f"max_sd={r['max_sd']:.4f} min_mean={r['min_mean']:.4f} "
              f"min_sd={r['min_sd']:.4f} norm_max_mean={r['norm_max_mean']:.4f} "
              f"corr_max_norm={corr(r['maxs'], r['norm_maxs']):.3f}")
    r2 = pair_stats(np.random.default_rng(29202), 128, 32, max(4, reps // 2))
    print(f"k=32 n=128 seed2 max_mean={r2['max_mean']:.4f} "
          f"min_mean={r2['min_mean']:.4f} norm_max_mean={r2['norm_max_mean']:.4f}")

    for n, k in ((128, 128), (128, 144), (128, 160), (128, 176),
                 (128, 192), (512, 192), (512, 256), (32, 128)):
        rr = reps if n < 512 else max(4, reps // 2)
        r = pair_stats(rng, n, k, rr)
        p = r["outside"]
        indep = math.exp(-r["pairs"] * p) if p > 0 else 1.0
        print(f"eps0.5 n={n} k={k} pairs={r['pairs']} reps={rr} "
              f"success={r['success']:.3f} outside={p:.3e} "
              f"indep_success_exp(-Mp)={indep:.3f} max_mean={r['max_mean']:.4f} "
              f"min_mean={r['min_mean']:.4f}")

    # Marginal outside rate from direct chi2 sampling (exact marginal).
    rng3 = np.random.default_rng(29203)
    draws = max(20000, int(5000000 * scale))
    for k in (128, 192, 256):
        x = rng3.chisquare(k, size=draws) / k
        p05 = float(((x < 0.5) | (x > 1.5)).mean())
        p025 = float(((x < 0.75) | (x > 1.25)).mean())
        print(f"chi2 marginal k={k} draws={draws} p_eps0.5={p05:.3e} "
              f"p_eps0.25={p025:.4f}")
    r = pair_stats(rng, 128, 128, reps, eps=0.25)
    print(f"eps0.25 n=128 k=128 success={r['success']:.3f} "
          f"outside={r['outside']:.4f}")


if __name__ == "__main__":
    main()
