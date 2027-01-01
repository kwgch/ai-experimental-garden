#!/usr/bin/env python3
"""exp710 (follow-up, transfer I x K): asymmetric contamination cliff.

Mixture (1-eps) N(0,1) + eps N(10,1). Symmetric trimmed-mean functional
(derived beforehand by numeric integration) jumps when eps > alpha and
keeps residual bias at alpha = eps; the median degrades smoothly.
One-sided (top-only) trimming overshoots negative when eps < alpha.
"""
import random
import statistics

ALPHAS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]


def trimmed_mean(sorted_x, alpha):
    n = len(sorted_x)
    k = int(alpha * n)
    core = sorted_x[k:n - k] if k else sorted_x
    return sum(core) / len(core)


def simulate(eps, n=200, reps=10000, seed=710):
    rng = random.Random(seed + int(eps * 100))
    est = {a: [] for a in ALPHAS}
    med, mean, onesided = [], [], []
    for _ in range(reps):
        x = sorted(rng.gauss(10, 1) if rng.random() < eps
                   else rng.gauss(0, 1) for _ in range(n))
        for a in ALPHAS:
            est[a].append(trimmed_mean(x, a))
        med.append(statistics.median(x))
        mean.append(statistics.mean(x))
        k = int(0.10 * n)
        onesided.append(sum(x[:n - k]) / (n - k))
    out = {a: (statistics.mean(v), statistics.median(v))
           for a, v in est.items()}
    out["median"] = (statistics.mean(med), statistics.median(med))
    out["mean"] = (statistics.mean(mean), statistics.median(mean))
    out["onesided10"] = (statistics.mean(onesided),
                         statistics.median(onesided))
    return out


def main():
    for eps in [0.05, 0.10, 0.20, 0.30, 0.40]:
        r = simulate(eps)
        print(f"== eps={eps} n=200 reps=10000 pop_mean={10*eps:.2f}")
        for key in ALPHAS + ["median", "mean", "onesided10"]:
            mean, median = r[key]
            print(f"  {key}: est_mean={mean:+.4f} est_median={median:+.4f}")


if __name__ == "__main__":
    main()
