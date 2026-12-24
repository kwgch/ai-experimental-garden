#!/usr/bin/env python3
"""Exp067 (follow-up, Uncertainty70): Ehrenfest mixing profile shape.

Lazy Ehrenfest, X0=0. Primary: exact DP distribution vs Bin(n, 1/2).
TV profile in c = (t - (n/2) log n)/n vs normal profile
2*Phi(exp(-c)/2) - 1 (standardised mean shift d = exp(-c)).
Bin(n, p_t) with p_t=(1-(1-1/n)^t)/2 is only an approximation: each ball's
marginal matches, but balls are not independent (one ball moves per step).
The DP cross-check caught this; binomial TV is reported for comparison.
Alternative: variance ramp-up distorts the profile away from normal.
Predictions 358-361.
"""
import math


def binom_pmf(n, p):
    pmf = [0.0] * (n + 1)
    if p == 0.0:
        pmf[0] = 1.0
        return pmf
    # recurrence from the mode for numerical stability
    mode = int((n + 1) * p)
    logpmf_mode = (math.lgamma(n + 1) - math.lgamma(mode + 1)
                   - math.lgamma(n - mode + 1)
                   + mode * math.log(p) + (n - mode) * math.log(1 - p))
    pmf[mode] = math.exp(logpmf_mode)
    for k in range(mode, n):
        pmf[k + 1] = pmf[k] * (n - k) / (k + 1) * p / (1 - p)
    for k in range(mode, 0, -1):
        pmf[k - 1] = pmf[k] * k / (n - k + 1) * (1 - p) / p
    s = sum(pmf)
    return [v / s for v in pmf]


def tv_at(n, t):
    p_t = (1 - (1 - 1 / n) ** t) / 2
    a = binom_pmf(n, p_t)
    b = binom_pmf(n, 0.5)
    return 0.5 * sum(abs(u - v) for u, v in zip(a, b))


def normal_profile(c):
    d = math.exp(-c)
    return math.erf(d / (2 * math.sqrt(2)))  # 2*Phi(d/2)-1


def dp_tv(n, t):
    """Independent DP check (lazy chain), for small n."""
    dist = [0.0] * (n + 1)
    dist[0] = 1.0
    for _ in range(t):
        out = [0.0] * (n + 1)
        for x, p in enumerate(dist):
            if p == 0.0:
                continue
            out[x] += 0.5 * p
            if x < n:
                out[x + 1] += 0.5 * p * (n - x) / n
            if x > 0:
                out[x - 1] += 0.5 * p * x / n
        dist = out
    stat = binom_pmf(n, 0.5)
    return 0.5 * sum(abs(u - v) for u, v in zip(dist, stat))


def main():
    for n in (100, 400, 1600):
        for c in (-2, -1, 0, 1, 2):
            t = round((n / 2) * math.log(n) + c * n)
            print(f"n={n} c={c} t={t} TV_dp={dp_tv(n, t):.4f} "
                  f"TV_binom_approx={tv_at(n, t):.4f} "
                  f"normal_profile={normal_profile(c):.4f}")
    print(f"collapse c=0: |TV1600-TV100|="
          f"{abs(dp_tv(1600, round(800*math.log(1600))) - dp_tv(100, round(50*math.log(100)))):.4f}")


if __name__ == "__main__":
    main()
