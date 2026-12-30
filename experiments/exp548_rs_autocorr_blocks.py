#!/usr/bin/env python3
"""Follow-up 548: RS/TM autocorrelation lags, aligned block sums, max scaling."""
import math, statistics, sys
from collections import Counter

def tm_signs(n):
    a = [1]
    while len(a) < n:
        a = a + [-v for v in a]
    return a[:n]

def rs_signs(n):
    r = [0] * n
    if n:
        r[0] = 1
    for m in range(n):
        if 2 * m < n:
            r[2 * m] = r[m]
        if 2 * m + 1 < n:
            r[2 * m + 1] = r[m] if m % 2 == 0 else -r[m]
    return r

def autocorr(signs, lag, n):
    return sum(signs[i] * signs[i + lag] for i in range(n)) / n

def block_sums(signs, block, count):
    return [sum(signs[b * block:(b + 1) * block]) for b in range(count)]

def prefix_maxima(signs, ks):
    """max_{N<=2^k}|S(N)| for each k in ks, one pass."""
    targets = {1 << k: k for k in ks}
    out = {}
    s = mx = 0
    for i, v in enumerate(signs, start=1):
        s += v
        mx = max(mx, abs(s))
        if i in targets:
            out[targets[i]] = mx
            if len(out) == len(ks):
                break
    return out

def main():
    smoke = "--smoke" in sys.argv
    K = 14 if smoke else 20
    N = 1 << K
    tm = tm_signs(N + 8)
    rs = rs_signs(N + 8)
    for lag in (1, 2, 3, 4):
        print("lag", lag, "rs_C", round(autocorr(rs, lag, N), 6),
              "tm_C", round(autocorr(tm, lag, N), 6))
    block = 1 << (K // 2)
    for name, signs in (("rs", rs), ("tm", tm)):
        bs = block_sums(signs, block, N // block)
        c = Counter(bs)
        print(name, "block", block, "values", sorted(c.items()),
              "zero_frac", round(c.get(0, 0) / len(bs), 4))
    ks = list(range(8, K + 1, 2))
    pm = prefix_maxima(rs, ks)
    print("rs_prefix_max", pm)
    print("rs_max_over_sqrt", {k: round(v / (1 << (k // 2)), 4) for k, v in pm.items()})
    if K >= 20:
        slope = (math.log2(pm[20]) - math.log2(pm[12])) / 8
        print("slope_k12_20", round(slope, 4))

if __name__ == "__main__":
    main()
