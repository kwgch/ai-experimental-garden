#!/usr/bin/env python3
"""Critical-window Poisson Galton-Watson total progeny (Uncertainty 117).

mu = 1 + c/sqrt(n). Finite tail P(T>n) via generalized Borel exact sum:
P(T=k) = (mu k)^(k-1) e^(-mu k)/k!, recurrence p_{k+1}/p_k =
mu e^-mu (1+1/k)^(k-1). For mu>1 the finite tail is q - CDF(n) where
q is the extinction probability (root of q = exp(mu(q-1)), Newton),
NOT 1 - CDF(n) (that includes the survival atom).

Scaling prediction: sqrt(n) P(T>n) -> F(c) with
F(c) = (2/sqrt(2pi)) [e^{-c^2/2} - sqrt(pi c^2/2) erfc(|c|/sqrt2)],
which is even in c; F(0)=sqrt(2/pi)=0.7979.
"""
import math


def extinction(mu):
    if mu <= 1.0:
        return 1.0
    q = 1.0 - 2.0 * (mu - 1.0) / mu ** 2  # near-critical expansion
    for _ in range(100):
        f = math.exp(mu * (q - 1.0)) - q
        d = mu * math.exp(mu * (q - 1.0)) - 1.0
        step = f / d
        q -= step
        if abs(step) < 1e-15:
            break
    return q


def finite_tail(mu, n):
    p = math.exp(-mu)
    cdf = 0.0
    base = mu * math.exp(-mu)
    for k in range(1, n + 1):
        cdf += p
        if k < n:
            p *= base * (1 + 1 / k) ** (k - 1)
    return extinction(mu) - cdf


def scaling_F(c):
    a = c * c / 2.0
    return (2.0 / math.sqrt(2 * math.pi)) * (
        math.exp(-a) - math.sqrt(math.pi * a) * math.erfc(abs(c) / math.sqrt(2)))


def main():
    for n in (10000, 40000):
        print("n=%d" % n)
        vals = {}
        for c in (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0):
            mu = 1.0 + c / math.sqrt(n)
            tail = finite_tail(mu, n)
            vals[c] = tail
            print("  c=%+.1f mu=%.6f sqrt(n)P(T>n)=%.5f F(c)=%.5f ratio=%.4f"
                  % (c, mu, math.sqrt(n) * tail, scaling_F(c),
                     math.sqrt(n) * tail / scaling_F(c)))
        print("  symmetry c=1: %.5f  c=2: %.5f  c=0.5: %.5f"
              % (vals[1.0] / vals[-1.0], vals[2.0] / vals[-2.0],
                 vals[0.5] / vals[-0.5]))


if __name__ == "__main__":
    main()
