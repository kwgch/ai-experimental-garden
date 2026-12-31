"""exp669: Is the Mertens function M(x)=sum_{n<=x} mu(n) a random walk?

Exact sieve to N=2e6. RW model: mu nonzero density 6/pi^2=0.6079,
independent signs => sd(M(x))=sqrt(0.6079 x). Liouville sum L(x) is the
alternative mechanism (density 1, negative Polya bias).
"""
import math
import sys

import numpy as np

DENSITY = 6.0 / math.pi**2


def primes_upto(n):
    sieve = bytearray(b"\x01") * (n + 1)
    sieve[0:2] = b"\x00\x00"
    for i in range(2, int(n**0.5) + 1):
        if sieve[i]:
            sieve[i * i :: i] = b"\x00" * len(sieve[i * i :: i])
    return [i for i in range(2, n + 1) if sieve[i]]


def mu_lambda(n):
    mu = np.ones(n + 1, dtype=np.int8)
    lam = np.ones(n + 1, dtype=np.int8)
    mu[0] = 0
    lam[0] = 0
    for p in primes_upto(n):
        mu[p::p] *= -1
        q = p
        while q <= n:
            lam[q::q] *= -1
            if q > n // p:
                break
            q *= p
    for p in primes_upto(int(n**0.5)):
        mu[p * p :: p * p] = 0
    return mu, lam


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2_000_000
    mu, lam = mu_lambda(n)
    m = np.cumsum(mu, dtype=np.int64)
    lsum = np.cumsum(lam, dtype=np.int64)
    for x in [1_000, 10_000, 100_000, 1_000_000, 2_000_000]:
        if x <= n:
            print(f"x={x} M={m[x]} M/sqrt(x)={m[x]/math.sqrt(x):.4f} "
                  f"RWsd={math.sqrt(DENSITY*x):.1f} L={lsum[x]}")
    x = np.arange(1000, min(n, 1_000_000) + 1)
    ratio = m[x] / np.sqrt(x)
    i = int(np.argmax(np.abs(ratio)))
    print(f"max|M|/sqrt(x) x in [1000,1e6]: {abs(ratio[i]):.4f} at x={x[i]} M={m[x[i]]}")
    nn = min(n, 1_000_000)
    q = (2.0 / nn**2) * float(np.sum(m[1:nn + 1].astype(np.float64) ** 2)) / DENSITY
    print(f"Q time-avg-square ratio N={nn}: {q:.4f} (RW=1)")
    print(f"zeros of M up to {nn}: {int(np.sum(m[1:nn + 1] == 0))} "
          f"(RW returns ~{math.sqrt(2*DENSITY*nn/math.pi):.0f})")
    print(f"M/sqrt(x) x in [1000,1e6]: mean={ratio.mean():.4f} "
          f"median={np.median(ratio):.4f} sd={ratio.std():.4f}")
    print(f"sign shares x in [1,1e6]: neg={np.mean(m[1:nn+1]<0):.4f} "
          f"pos={np.mean(m[1:nn+1]>0):.4f}")


if __name__ == "__main__":
    main()
