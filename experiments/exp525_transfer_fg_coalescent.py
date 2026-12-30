#!/usr/bin/env python3
"""exp525 transfer F x G: Kingman coalescent height saturation vs last-pair dominance.

T_k ~ Exp(C(k,2)) independent, k=2..n.  H_n = sum T_k.
F (invariance): E[H_n] = 2(1-1/n) saturates.
G (extreme/max): T_2 alone carries ~86% of Var(H) and is the max stage ~69%.
Alternative mechanism: Yule-like T_k ~ Exp(k) (mean sum 1/k, log growth).
Robustness: mean-preserving lognormal rate multipliers per stage.
"""
import math
import random
import statistics


def theory(n):
    mean = sum(2.0 / (k * (k - 1)) for k in range(2, n + 1))
    var = sum(4.0 / (k * k * (k - 1) * (k - 1)) for k in range(2, n + 1))
    return mean, var


def simulate(n, reps, seed, mode="kingman"):
    rng = random.Random(seed)
    heights, t2s, max_is_t2, t2_gt_rest, lengths = [], [], 0, 0, []
    for _ in range(reps):
        stages = []
        for k in range(2, n + 1):
            if mode == "kingman":
                rate = k * (k - 1) / 2.0
            elif mode == "yule":
                rate = float(k)
            elif mode == "hetero":
                rate = k * (k - 1) / 2.0 * math.exp(rng.gauss(0.0, 0.5) - 0.125)
            else:
                raise ValueError(mode)
            stages.append(rng.expovariate(rate))
        # stages[0] is k=2 (last pair), stages[-1] is k=n
        h = sum(stages)
        heights.append(h)
        t2s.append(stages[0])
        lengths.append(sum((k) * stages[k - 2] for k in range(2, n + 1)))
        if stages[0] == max(stages):
            max_is_t2 += 1
        if stages[0] > h - stages[0]:
            t2_gt_rest += 1
    return {
        "n": n, "reps": reps, "mode": mode,
        "mean": statistics.mean(heights),
        "se": statistics.stdev(heights) / math.sqrt(reps),
        "median": statistics.median(heights),
        "var": statistics.variance(heights),
        "t2_var_share": statistics.variance(t2s) / statistics.variance(heights),
        "p_t2_max": max_is_t2 / reps,
        "p_t2_gt_rest": t2_gt_rest / reps,
        "length_mean": statistics.mean(lengths),
        "length_rel_sd": statistics.stdev(lengths) / statistics.mean(lengths),
    }


def main():
    for n, reps, seed in [(10, 20000, 52510), (100, 20000, 525100), (1000, 5000, 5251000)]:
        r = simulate(n, reps, seed)
        tm, tv = theory(n)
        print(f"kingman n={n} reps={reps} mean={r['mean']:.4f} se={r['se']:.4f} "
              f"theory_mean={tm:.4f} median={r['median']:.4f} var={r['var']:.4f} theory_var={tv:.4f} "
              f"t2_var_share={r['t2_var_share']:.4f} p_t2_max={r['p_t2_max']:.4f} "
              f"p_t2_gt_rest={r['p_t2_gt_rest']:.4f} length_mean={r['length_mean']:.4f} "
              f"length_rel_sd={r['length_rel_sd']:.4f}", flush=True)
    r = simulate(100, 20000, 525201, mode="yule")
    print(f"yule n=100 mean={r['mean']:.4f} se={r['se']:.4f} theory={sum(1/k for k in range(2,101)):.4f} "
          f"median={r['median']:.4f} p_t2_max={r['p_t2_max']:.4f}", flush=True)
    r = simulate(100, 20000, 525202, mode="hetero")
    print(f"hetero n=100 mean={r['mean']:.4f} se={r['se']:.4f} ratio_vs_1.98={r['mean']/1.98:.4f} "
          f"median={r['median']:.4f} t2_var_share={r['t2_var_share']:.4f}", flush=True)


if __name__ == "__main__":
    main()
