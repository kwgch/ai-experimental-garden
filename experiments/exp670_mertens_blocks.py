"""exp670 (follow-up): Mertens block increments, sign runs, mu density.

Blocks of 1e4 up to 2e6: increment sd vs independent-RW 78.0, lag-1
autocorrelation, longest same-sign run of M (zeros break), max Liouville
sum on [100,2e6], mu nonzero density vs 6/pi^2, sign balance.
"""
import math
import sys

import numpy as np

from exp669_mertens_random_walk import DENSITY, mu_lambda


def longest_run(m):
    sign = np.sign(m[1:])
    best = (0, 0, 0)  # length, start x, sign
    start = 0
    for i in range(1, len(sign) + 1):
        if i == len(sign) or sign[i] != sign[start]:
            if sign[start] != 0 and i - start > best[0]:
                best = (i - start, start + 1, int(sign[start]))
            start = i
    return best


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2_000_000
    mu, lam = mu_lambda(n)
    m = np.cumsum(mu, dtype=np.int64)
    lsum = np.cumsum(lam, dtype=np.int64)
    block = 10_000
    edges = m[0:n + 1:block]
    d = np.diff(edges).astype(np.float64)
    rw_sd = math.sqrt(DENSITY * block)
    print(f"blocks={len(d)} increment mean={d.mean():.2f} median={np.median(d):.1f} "
          f"sd={d.std(ddof=1):.2f} RWsd={rw_sd:.2f} ratio={d.std(ddof=1)/rw_sd:.4f}")
    print(f"increment min={d.min():.0f} max={d.max():.0f}")
    lag1 = float(np.corrcoef(d[:-1], d[1:])[0, 1])
    print(f"lag1 autocorr={lag1:.4f}")
    length, start, sgn = longest_run(m)
    print(f"longest same-sign run: length={length} start x={start} sign={sgn}")
    seg = lsum[100:n + 1]
    i = int(np.argmax(seg))
    print(f"max L(x) x in [100,{n}]: {seg[i]} at x={i + 100}; L({n})={lsum[n]}")
    nz = mu[1:n + 1] != 0
    print(f"mu nonzero density={nz.mean():.6f} (6/pi^2={DENSITY:.6f})")
    print(f"plus share among nonzero={np.mean(mu[1:n+1][nz] > 0):.6f}")
    print(f"M({n})={m[n]}")


if __name__ == "__main__":
    main()
