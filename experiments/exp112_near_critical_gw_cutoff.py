#!/usr/bin/env python3
"""Near-critical (subcritical) Poisson Galton-Watson total progeny.

Generalized Borel: P(T=n) = (mu n)^(n-1) e^(-mu n) / n!
p1 = e^-mu, p_{n+1}/p_n = mu e^-mu (1+1/n)^(n-1).
Exact sums to N=600000 (tail e^(-I N) negligible for mu<=0.99).
"""
import math

N = 600000
CASES = [(0.99, (10000, 20000)), (0.98, (2500,)), (0.95, (1000,))]


def pmf(mu, n):
    if n == 1:
        return math.exp(-mu)
    return math.exp((n - 1) * math.log(mu * n) - mu * n - math.lgamma(n + 1))


def analyse(mu, thresholds, n_max=N):
    p = math.exp(-mu)
    total = 0.0
    mean = 0.0
    cdf_at = {}
    base = mu * math.exp(-mu)
    for n in range(1, n_max + 1):
        total += p
        mean += n * p
        if n in thresholds:
            cdf_at[n] = total
        if n < n_max:
            p *= base * (1 + 1 / n) ** (n - 1)
    surv = {thr: 1.0 - cdf_at[thr] for thr in thresholds}
    return surv, mean, total


def main():
    got = {}
    for mu, thrs in CASES:
        surv, mean, total = analyse(mu, thrs)
        got[mu] = surv
        rate = mu - 1 - math.log(mu)
        print("mu=%.2f I=%.8f 1/I=%.1f mean=%.6f (theory %.4f) total=%.12f surv=%s"
              % (mu, rate, 1 / rate, mean, 1 / (1 - mu), total,
                 {k: round(v, 8) for k, v in surv.items()}))
    print("collapse ratio P_.98(T>2500)/P_.99(T>10000)=%.5f"
          % (got[0.98][2500] / got[0.99][10000]))
    print("mu.99 ratio P>20000/P>10000=%.5f" % (got[0.99][20000] / got[0.99][10000]))


if __name__ == "__main__":
    main()
