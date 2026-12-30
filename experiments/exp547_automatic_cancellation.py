#!/usr/bin/env python3
"""Transfer F x B: Thue-Morse vs Rudin-Shapiro partial-sum cancellation.

TM a(n)=(-1)^popcount(n): pair cancellation, max|S|=1.
RS r(n)=(-1)^{#11 in binary n}: endpoint S(2^20)=1024, max sqrt(N) scale.
Random sign walk (alternative mechanism) via 16-bit chunk table.
"""
import random, statistics, struct, sys

def tm_signs(n):
    """First n Thue-Morse signs by doubling: block, then negated block."""
    a = [1]
    while len(a) < n:
        a = a + [-v for v in a]
    return a[:n]

def rs_signs(n):
    """First n Rudin-Shapiro signs: r(2m)=r(m), r(2m+1)=(-1)^m r(m)."""
    r = [0] * n
    if n:
        r[0] = 1
    for m in range(n):
        if 2 * m < n:
            r[2 * m] = r[m]
        if 2 * m + 1 < n:
            r[2 * m + 1] = r[m] if m % 2 == 0 else -r[m]
    return r

def partial_stats(signs, upto):
    """S(N)=sum_{n<N} signs[n] for N=1..upto: endpoint, max|S|, mean/median |S|."""
    s = 0
    absvals = []
    mx = 0
    for i in range(upto):
        s += signs[i]
        a = abs(s)
        absvals.append(a)
        if a > mx:
            mx = a
    return {"endpoint": s, "max_abs": mx,
            "mean_abs": statistics.fmean(absvals),
            "median_abs": statistics.median(absvals)}

def shifted_max_dev(signs, start, end):
    """max |S(N)-S(start)| for N in (start, end]."""
    base = sum(signs[:start])
    s = base
    mx = 0
    for i in range(start, end):
        s += signs[i]
        mx = max(mx, abs(s - base))
    return mx

# 16-bit chunk table for random-walk max: (total, max prefix, min prefix)
def _chunk_table():
    table = []
    for v in range(65536):
        s = mx = mn = 0
        for b in range(16):
            s += 1 if (v >> b) & 1 else -1
            mx = max(mx, s)
            mn = min(mn, s)
        table.append((s, mx, mn))
    return table

CHUNKS = _chunk_table()

def random_walk_max(nbits, rng):
    """Exact max|S(N)|, N<=nbits (multiple of 16), for a random sign walk."""
    data = rng.randbytes(nbits // 8)
    words = struct.unpack("<%dH" % (nbits // 16), data)
    s = 0
    mx = 0
    for w in words:
        total, cmax, cmin = CHUNKS[w]
        cand = s + cmax
        if cand > mx:
            mx = cand
        cand = -(s + cmin)
        if cand > mx:
            mx = cand
        s += total
    return mx

def main():
    smoke = "--smoke" in sys.argv
    K = 14 if smoke else 20
    N = 1 << K
    tm = tm_signs(2 * N)
    rs = rs_signs(2 * N)
    print("K", K, "N", N)
    print("tm", partial_stats(tm, N))
    print("rs", partial_stats(rs, N))
    print("rs_shifted_max_dev", shifted_max_dev(rs, N, 2 * N))
    print("tm_shifted_max_dev", shifted_max_dev(tm, N, 2 * N))
    seeds = 20 if smoke else 200
    maxima = [random_walk_max(N, random.Random(1000 + i)) for i in range(seeds)]
    print("random_max_median", statistics.median(maxima),
          "mean", round(statistics.fmean(maxima), 1),
          "sd", round(statistics.pstdev(maxima), 1),
          "min", min(maxima), "max", max(maxima), "seeds", seeds)

if __name__ == "__main__":
    main()
