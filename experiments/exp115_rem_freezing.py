#!/usr/bin/env python3
"""Random energy model extremes: Gaussian max fluctuations shrink like
1/sqrt(log N), exponential max fluctuations stay O(1); Gibbs weights
exp(beta X) freeze (participation ratio Y2 = sum w^2) as beta/a_N crosses 1.

X_i iid standard normal, N = 2^10 and 2^18. a_N = sqrt(2 log N).
Robustness variant: iid Exp(1) max / gap / sd at N = 2^18.
"""
import math

import numpy as np

CS = (0.25, 0.75, 1.5)


def gumbel_centering(n):
    a = math.sqrt(2 * math.log(n))
    b = a - (math.log(math.log(n)) + math.log(4 * math.pi)) / (2 * a)
    return a, b


def summarize(x):
    x = np.asarray(x, dtype=float)
    return {
        "mean": float(x.mean()),
        "sd": float(x.std(ddof=1)),
        "se": float(x.std(ddof=1) / math.sqrt(len(x))),
        "median": float(np.median(x)),
    }


def run_gaussian(n, trials, seed):
    rng = np.random.default_rng(seed)
    a, _ = gumbel_centering(n)
    maxs = np.empty(trials)
    gaps = np.empty(trials)
    y2 = {c: np.empty(trials) for c in CS}
    for t in range(trials):
        x = rng.standard_normal(n)
        top2 = np.partition(x, n - 2)[n - 2:]
        mx = float(top2.max())
        maxs[t] = mx
        gaps[t] = mx - float(top2.min())
        d = x - mx  # <= 0, stable Gibbs weights up to a common factor
        for c in CS:
            w = np.exp(c * a * d)
            s = w.sum()
            y2[c][t] = float((w * w).sum() / (s * s))
    return {"max": summarize(maxs), "gap": summarize(gaps),
            "y2": {c: summarize(y2[c]) for c in CS}}


def run_exponential(n, trials, seed):
    rng = np.random.default_rng(seed)
    maxs = np.empty(trials)
    gaps = np.empty(trials)
    for t in range(trials):
        x = rng.exponential(1.0, n)
        top2 = np.partition(x, n - 2)[n - 2:]
        maxs[t] = float(top2.max())
        gaps[t] = float(top2.max() - top2.min())
    return {"max": summarize(maxs), "gap": summarize(gaps)}


def main():
    for n, trials, seed in [(2**10, 5000, 115010), (2**18, 500, 115018),
                            (2**18, 250, 215018)]:
        a, b = gumbel_centering(n)
        r = run_gaussian(n, trials, seed)
        print(f"gaussian N=2^{int(math.log2(n))} trials={trials} seed={seed} "
              f"a={a:.4f} b={b:.4f} theory_mean={b + 0.5772156649 / a:.4f} "
              f"theory_sd={math.pi / (math.sqrt(6) * a):.4f}")
        print(f"  max mean={r['max']['mean']:.4f} se={r['max']['se']:.4f} "
              f"sd={r['max']['sd']:.4f} median={r['max']['median']:.4f}")
        print(f"  gap mean={r['gap']['mean']:.4f} se={r['gap']['se']:.4f} "
              f"median={r['gap']['median']:.4f} theory_mean={1 / a:.4f}")
        for c in CS:
            s = r["y2"][c]
            print(f"  Y2 c={c} mean={s['mean']:.6g} se={s['se']:.3g} "
                  f"median={s['median']:.6g} sd={s['sd']:.4g}")
    n = 2**18
    r = run_exponential(n, 500, 315018)
    print(f"exponential N=2^18 trials=500 theory_mean={math.log(n) + 0.5772156649:.4f} "
          f"theory_sd={math.pi / math.sqrt(6):.4f}")
    print(f"  max mean={r['max']['mean']:.4f} se={r['max']['se']:.4f} "
          f"sd={r['max']['sd']:.4f} median={r['max']['median']:.4f}")
    print(f"  gap mean={r['gap']['mean']:.4f} se={r['gap']['se']:.4f} "
          f"median={r['gap']['median']:.4f}")


if __name__ == "__main__":
    main()
