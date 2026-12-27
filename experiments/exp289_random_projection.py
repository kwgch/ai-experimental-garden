#!/usr/bin/env python3
"""Experiment 289: Johnson-Lindenstrauss random projection distortion.

Gaussian points: projected points Y (n x k), entries N(0, 1/k), so a pair's
squared-distance ratio to its expectation 2 is exactly chi2_k / k.
We measure sd / extremes over all pairs, all-pairs success at eps=0.5,
Rademacher projection on sparse difference vectors (s equal coordinates),
and Achlioptas sparse projection as robustness.
Scale via env EXP289_SCALE for smoke runs.
"""
import math
import os
import random
import statistics
from operator import mul


def pair_ratios(Y, k):
    """All pair squared distances / 2 for projected points Y."""
    n = len(Y)
    g = [sum(v * v for v in y) for y in Y]
    out = []
    for i in range(n):
        yi = Y[i]
        gi = g[i]
        for j in range(i + 1, n):
            d2 = gi + g[j] - 2.0 * sum(map(mul, yi, Y[j]))
            out.append(d2 / 2.0)
    return out


def gaussian_points(rng, n, k):
    sd = 1.0 / math.sqrt(k)
    return [[rng.gauss(0.0, sd) for _ in range(k)] for _ in range(n)]


def run_gaussian(reps, seed, n=128, ks=(8, 16, 32, 64, 128)):
    rng = random.Random(seed)
    res = {}
    for k in ks:
        ratios = []
        maxs, mins, successes = [], [], 0
        for _ in range(reps):
            r = pair_ratios(gaussian_points(rng, n, k), k)
            ratios.extend(r)
            maxs.append(max(r))
            mins.append(min(r))
            if all(0.5 <= v <= 1.5 for v in r):
                successes += 1
        outside = sum(1 for v in ratios if v < 0.5 or v > 1.5) / len(ratios)
        res[k] = {
            "mean": statistics.fmean(ratios),
            "sd": statistics.pstdev(ratios),
            "median": statistics.median(ratios),
            "max_mean": statistics.fmean(maxs),
            "max_sd": statistics.pstdev(maxs),
            "min_mean": statistics.fmean(mins),
            "outside": outside,
            "success": successes / reps,
            "pairs": len(ratios) // reps,
        }
    return res


def sparse_diff_ratios(rng, trials, k, s, kind):
    """Project a unit diff with s equal coords 1/sqrt(s); return ratios.

    kind: 'rademacher' entries +-1/sqrt(k); 'gaussian' N(0,1/k);
    'achlioptas' sqrt(3/k)*{+1,-1} w.p. 1/6 each, else 0.
    Ratio = ||A v||^2 (expectation 1).
    """
    out = []
    inv_sqrt_s = 1.0 / math.sqrt(s)
    for _ in range(trials):
        total = 0.0
        for _row in range(k):
            if kind == "rademacher":
                coord = sum(rng.choice((-1.0, 1.0)) for _ in range(s)) \
                    * inv_sqrt_s / math.sqrt(k)
            elif kind == "gaussian":
                coord = rng.gauss(0.0, 1.0 / math.sqrt(k))  # exact for any unit v
            elif kind == "achlioptas":
                acc = 0.0
                for _ in range(s):
                    u = rng.random()
                    if u < 1.0 / 6.0:
                        acc += 1.0
                    elif u < 1.0 / 3.0:
                        acc -= 1.0
                coord = acc * inv_sqrt_s * math.sqrt(3.0 / k)
            else:
                raise ValueError(kind)
            total += coord * coord
        out.append(total)
    return out


def main():
    scale = float(os.environ.get("EXP289_SCALE", "1"))
    reps = max(2, int(100 * scale))
    trials = max(100, int(20000 * scale))
    print(f"scale={scale} reps={reps} trials={trials} n=128 pairs=8128")
    res = run_gaussian(reps, seed=28901)
    for k, r in res.items():
        print(f"gauss k={k} mean={r['mean']:.4f} sd={r['sd']:.4f} "
              f"theory_sd={math.sqrt(2/k):.4f} median={r['median']:.4f} "
              f"max_mean={r['max_mean']:.4f} max_sd={r['max_sd']:.4f} "
              f"min_mean={r['min_mean']:.4f} outside={r['outside']:.5f} "
              f"success_eps0.5={r['success']:.3f}")
    res2 = run_gaussian(max(2, reps // 2), seed=28902, ks=(32, 128))
    for k, r in res2.items():
        print(f"gauss seed2 k={k} sd={r['sd']:.4f} max_mean={r['max_mean']:.4f} "
              f"min_mean={r['min_mean']:.4f} success_eps0.5={r['success']:.3f}")
    print(f"sd_ratio_k8_k64={res[8]['sd']/res[64]['sd']:.4f}")
    rng = random.Random(28903)
    for kind, s in [("rademacher", 1), ("rademacher", 2), ("rademacher", 4),
                    ("rademacher", 64), ("gaussian", 1),
                    ("achlioptas", 1), ("achlioptas", 64)]:
        r = sparse_diff_ratios(rng, trials, 32, s, kind)
        print(f"{kind} s={s} k=32 mean={statistics.fmean(r):.4f} "
              f"sd={statistics.pstdev(r):.4f} median={statistics.median(r):.4f} "
              f"min={min(r):.4f} max={max(r):.4f}")


if __name__ == "__main__":
    main()
