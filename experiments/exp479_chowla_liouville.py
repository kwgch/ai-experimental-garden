#!/usr/bin/env python3
"""exp479 Chowla/Liouville two-point correlation finite size (theme 6).

C(N) = (1/N) sum_{n<=N} lambda(n) lambda(n+1), lambda = (-1)^Omega(n).
Random model: sd = 1/sqrt(N) (lag covariances are Chowla correlations
themselves). Alternative mechanism: persistent negative bias b, then
C(N) ~ b at all large N and dyadic block means stay negative.
Discriminators: checkpoint scaling, log-average (Tao's version -> 0),
dyadic block sign fraction, odd/even split (robustness variant).
Exact sieve: toggle multiples of p^k for every prime power p^k.
"""
import math
import sys
import time

import numpy as np


def primes_upto(n):
    sieve = bytearray(b"\x01") * (n + 1)
    sieve[0:2] = b"\x00\x00"
    for i in range(2, int(n ** 0.5) + 1):
        if sieve[i]:
            sieve[i * i::i] = b"\x00" * ((n - i * i) // i + 1)
    return [i for i in range(2, n + 1) if sieve[i]]


def lambda_mu(N):
    """lambda[0..N], mu[0..N] as int8 arrays (index 0 unused)."""
    lam = np.ones(N + 1, dtype=np.int8)
    mu = np.ones(N + 1, dtype=np.int8)
    for p in primes_upto(N):
        lam[p::p] *= -1
        mu[p::p] *= -1
        q = p * p
        while q <= N:
            lam[q::q] *= -1          # exponent >=2 contributes another flip
            if q == p * p:
                mu[q::q] = 0         # not squarefree
            if q > N // p:
                break
            q *= p
    lam[0] = 0
    mu[0] = 0
    return lam, mu


def main():
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 10_000_000
    t0 = time.time()
    lam, _ = lambda_mu(N + 2)
    print(f"sieve N={N} {time.time()-t0:.1f}s lam[:21]={list(lam[:21])}")
    t = (lam[1:N + 1].astype(np.int16) * lam[2:N + 2]).astype(np.int8)
    for M in [10**4, 10**5, 3 * 10**5, 10**6, 3 * 10**6, N]:
        if M > N:
            continue
        s = int(t[:M].sum(dtype=np.int64))
        print(f"checkpoint M={M} S={s} C={s/M:.6f} z={s/math.sqrt(M):.2f} "
              f"random_sd={1/math.sqrt(M):.6f}")
    # log-average, n=1000..N, chunked
    num = 0.0
    den = 0.0
    for a in range(1000, N, 1_000_000):
        b = min(a + 1_000_000, N)
        idx = np.arange(a, b, dtype=np.float64)      # n values; t index n-1
        num += float((t[a - 1:b - 1].astype(np.float64) / idx).sum())
        den += float((1.0 / idx).sum())
    print(f"logavg L={num/den:.6f} den={den:.3f}")
    # dyadic blocks
    neg = tot = 0
    for k in range(10, 30):
        a, b = 2 ** k, min(2 ** (k + 1), N)
        if a >= N:
            break
        s = int(t[a - 1:b - 1].sum(dtype=np.int64))
        neg += s < 0
        tot += 1
        print(f"dyadic k={k} [{a},{b}) mean={s/(b-a):.6f} z={s/math.sqrt(b-a):.2f}")
    print(f"dyadic negative fraction {neg}/{tot} = {neg/tot:.3f}")
    odd = int(t[0::2].sum(dtype=np.int64)); no = len(t[0::2])
    even = int(t[1::2].sum(dtype=np.int64)); ne = len(t[1::2])
    print(f"odd n: C={odd/no:.6f} (n={no})  even n: C={even/ne:.6f} (n={ne}) "
          f"diff={odd/no-even/ne:.6f}")
    print(f"elapsed {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
