#!/usr/bin/env python3
"""Exp066: secretary problem -- sharp or flat optimum, and objective change.

Threshold strategy: reject first r candidates, then take the first record
(better than all before); if none, take the last.
Exact P(best) = (r/n) * sum_{k=r}^{n-1} 1/k.
MC via record lists of iid uniform values (common random numbers across x):
chosen value for threshold r is the first record after r, else last value;
it is the overall best iff that record is the global max.
Alternative mechanism: sharp peak (threshold misspecification is costly).
Robustness: n=100 vs 1000, and objective change P(best) -> E[value].
Predictions 351-357.
"""
import math
import random


def exact_p(n, r):
    if r <= 0:
        return 1.0 / n
    return (r / n) * sum(1.0 / k for k in range(r, n))


def simulate(n, xs, trials, seed):
    """Return {x: (p_best, mean_value)} using shared record lists."""
    rng = random.Random(seed)
    hits = {x: 0 for x in xs}
    totals = {x: 0.0 for x in xs}
    for _ in range(trials):
        records = []  # (position 1-based, value)
        best = -1.0
        last = 0.0
        for i in range(1, n + 1):
            v = rng.random()
            last = v
            if v > best:
                best = v
                records.append((i, v))
        for x in xs:
            r = int(x * n)
            chosen = last
            for pos, v in records:
                if pos > r:
                    chosen = v
                    break
            totals[x] += chosen
            if chosen == best:
                hits[x] += 1
    return {x: (hits[x] / trials, totals[x] / trials) for x in xs}


def main():
    xs = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 1 / math.e, 0.4, 0.5, 0.6, 0.7]
    for n, trials in [(1000, 15000), (100, 60000)]:
        res = simulate(n, xs, trials, seed=20261225)
        print(f"n={n} trials={trials}")
        for x in xs:
            p, ev = res[x]
            r = int(x * n)
            se = math.sqrt(p * (1 - p) / trials)
            print(f"  x={x:.3f} r={r} P_best_mc={p:.4f} (SE {se:.4f}) "
                  f"P_best_exact={exact_p(n, r):.4f} E_value={ev:.4f}")
    # exact flatness summary
    pmax = max(exact_p(1000, r) for r in range(1, 1000))
    print(f"exact n=1000 max={pmax:.4f} "
          f"flatness_gap={pmax - min(exact_p(1000, 200), exact_p(1000, 500)):.4f}")


if __name__ == "__main__":
    main()
