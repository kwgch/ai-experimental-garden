"""exp212 follow-up (Uncertainty211): discrete records beyond H_m.
Centre check: n positions, m values; record counts are bounded/light-tailed
so mean is the right summary, median/sd reported alongside. Weak records
(ties count) have a Binomial-like linear term n/m.
Alternative mechanisms: weak records also saturate at H_m; non-uniform
values still give H_m.
Robustness: m=1000 strict records.
Exact formulas (derived before running):
  strict finite n: E = sum_k (1/k)(1-(1-k/m)^n), k=1..m
  weak:            E = n/m + H_{m-1} (asymptotically exact, finite-n
                   correction < 1e-4 for the cases here)
  non-uniform:     E_inf = sum_v p_v / (p_v + P(>v))
"""
import math
import sys

import numpy as np


def strict_counts(m, n, trials, rng, track_values=()):
    """Strict record counts for uniform {1..m}; stops early at value m.
    Also returns indicator matrix columns for track_values."""
    counts = np.zeros(trials, dtype=int)
    indicators = {v: np.zeros(trials, dtype=int) for v in track_values}
    for t in range(trials):
        best = 0
        seen_record_values = []
        for _ in range(n):
            x = int(rng.integers(1, m + 1))
            if x > best:
                best = x
                counts[t] += 1
                seen_record_values.append(x)
                if best == m:
                    break
        for v in track_values:
            indicators[v][t] = 1 if v in seen_record_values else 0
    return counts, indicators


def weak_counts(m, n, trials, rng):
    draws = rng.integers(1, m + 1, size=(trials, n))
    running_max = np.maximum.accumulate(draws, axis=1)
    # weak record at position i: draw >= max of previous (first always)
    prev_max = np.empty_like(running_max)
    prev_max[:, 0] = 0
    prev_max[:, 1:] = running_max[:, :-1]
    return np.sum(draws >= prev_max, axis=1)


def nonuniform_strict_counts(probs, n, trials, rng):
    cdf = np.cumsum(probs)
    m = len(probs)
    counts = np.zeros(trials, dtype=int)
    for t in range(trials):
        best = -1
        for _ in range(n):
            x = int(np.searchsorted(cdf, rng.random()))
            if x > best:
                best = x
                counts[t] += 1
                if best == m - 1:
                    break
    return counts


def report(name, counts, formula):
    mean = counts.mean()
    se = counts.std(ddof=1) / math.sqrt(len(counts))
    print(f"{name}: mean={mean:.4f} (SE {se:.4f}) median={np.median(counts):.1f} "
          f"sd={counts.std(ddof=1):.4f} var={counts.var(ddof=1):.4f} "
          f"formula={formula:.4f} diff/SE={(mean - formula) / se:+.2f}")


def harmonic(m):
    return sum(1.0 / k for k in range(1, m + 1))


def main():
    smoke = "--smoke" in sys.argv
    rng = np.random.default_rng(20261227)
    big = 2000 if smoke else 20000
    mid = 500 if smoke else 4000
    print(f"exp212 discrete records (strict trials={big}, others={mid})")

    c, ind = strict_counts(100, 100, big, rng, track_values=(50, 90))
    report("strict m100 n100", c,
           sum((1 / k) * (1 - (1 - k / 100) ** 100) for k in range(1, 101)))
    c, ind = strict_counts(100, 10000, big, rng, track_values=(50, 90))
    report("strict m100 n10000", c, harmonic(100))
    corr = np.corrcoef(ind[50], ind[90])[0, 1]
    print(f"  corr(I_50,I_90)={corr:.4f} P(I_50)={ind[50].mean():.4f} "
          f"(theory {1/51:.4f}) P(I_90)={ind[90].mean():.4f} (theory {1/11:.4f})")

    report("weak m100 n1000", weak_counts(100, 1000, mid, rng),
           1000 / 100 + harmonic(99))
    report("weak m10 n1000", weak_counts(10, 1000, mid, rng),
           1000 / 10 + harmonic(9))

    for r in (0.8, 1.25):
        w = np.array([r ** v for v in range(20)])
        p = w / w.sum()
        formula = sum(p[v] / (p[v] + p[v + 1:].sum()) for v in range(20))
        report(f"nonuniform geom r={r} m20 n2000",
               nonuniform_strict_counts(p, 2000, mid, rng), formula)

    c, _ = strict_counts(1000, 10000, mid, rng)
    report("strict m1000 n10000 (robustness)", c,
           sum((1 / k) * (1 - (1 - k / 1000) ** 10000) for k in range(1, 1001)))
    # second seed headline
    rng2 = np.random.default_rng(777)
    c, _ = strict_counts(100, 10000, mid, rng2)
    report("strict m100 n10000 seed2", c, harmonic(100))


if __name__ == "__main__":
    main()
