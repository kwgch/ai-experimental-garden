#!/usr/bin/env python3
"""Exp070 (follow-up, Uncertainty72): secretary problem, expected-value
objective. Threshold r = observe first r, take first later record,
else take the last candidate. Candidate values iid Uniform[0,1].

Derivation: M = max of first r. Given M=m, with prob 1-m^(n-r) some
later candidate exceeds m and the first such is Uniform[m,1]
(mean (1+m)/2); else the last is Uniform[0,m] (mean m/2).
E|m = (1 + m - m^(n-r))/2. Integrating against density r m^(r-1):
E(r) = (1 + r/(r+1) - r/n)/2.  Maximised at r+1 = sqrt(n).
"""
import math
import random


def expected_value(n, r):
    if r == 0:
        return 0.5
    return (1.0 + r / (r + 1) - r / n) / 2.0


def optimal_r(n):
    # E is concave in r; scan near sqrt(n) is enough, but scan fully
    # for n <= 200000 as an independent check of the derivative claim.
    if n <= 200000:
        return max(range(n), key=lambda r: expected_value(n, r))
    c = int(math.sqrt(n))
    return max(range(max(0, c - 3), c + 4),
               key=lambda r: expected_value(n, r))


def simulate(n, r, trials, seed=11):
    rng = random.Random(seed)
    total = 0.0
    total2 = 0.0
    for _ in range(trials):
        m = max(rng.random() for _ in range(r)) if r else -1.0
        chosen = None
        last = None
        for _ in range(n - r):
            v = rng.random()
            last = v
            if v > m:
                chosen = v
                break
        if chosen is None:
            chosen = last
        total += chosen
        total2 += chosen * chosen
    mean = total / trials
    var = total2 / trials - mean * mean
    return mean, math.sqrt(var / trials)


def main():
    for n in (100, 1000, 10000, 100000, 1000000):
        r = optimal_r(n)
        print(f"n={n} r*={r} x*={r/n:.5f} sqrt(n)-1={math.sqrt(n)-1:.2f} "
              f"E*={expected_value(n, r):.5f} 1-1/sqrt(n)={1-1/math.sqrt(n):.5f}")
    n = 10000
    r_e = round(n / math.e)
    print(f"n={n} r(1/e)={r_e} E(1/e)={expected_value(n, r_e):.5f} "
          f"loss_vs_E*={expected_value(n, optimal_r(n)) - expected_value(n, r_e):.5f}")
    print(f"ratio r*(1e6)/r*(1e4)={optimal_r(10**6)/optimal_r(10**4):.3f}")
    for seed in (11, 23):
        mean, se = simulate(1000, 31, 200000, seed=seed)
        exact = expected_value(1000, 31)
        print(f"MC n=1000 r=31 seed={seed}: mean={mean:.5f} SE={se:.5f} "
              f"exact={exact:.5f} diff={mean-exact:+.5f}")


if __name__ == "__main__":
    main()
