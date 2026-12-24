#!/usr/bin/env python3
"""Exp069: prime races (Chebyshev bias), maximal gaps, twin primes.

Exact sieve up to N=5e7. Alternative mechanism: independent coins /
Cramer model, under which the mod-4 race difference would have
sd ~ sqrt(pi(N)) and lead sign ~50/50.
"""
import math

N = 50_000_000
X0 = 1000  # sign-occupancy window start


def sieve(limit):
    """Odd-only sieve; returns bytearray where index i <-> number 2i+1."""
    size = (limit + 1) // 2
    is_p = bytearray(b"\x01") * size
    is_p[0] = 0  # 1 is not prime
    for i in range(3, int(limit ** 0.5) + 1, 2):
        if is_p[i // 2]:
            step = i
            start = i * i // 2
            is_p[start::step] = b"\x00" * ((size - 1 - start) // step + 1)
    return is_p


def analyze(limit, x0=1000):
    is_p = sieve(limit)
    pi = 1  # prime 2
    d4 = 0   # pi(x;4,3) - pi(x;4,1)
    d3 = 1   # prime 2 is 2 mod 3
    twins = 0
    prev = 2
    max_gap = 0
    max_gap_at = None
    max_gap_1e7 = 0
    first_negative = None
    # sign occupancy of D4 over x in [x0, limit], weighted by segment length
    pos_weight = 0
    neg_weight = 0
    zero_weight = 0
    seg_start = None  # start of current constant-D4 segment inside window

    idx = is_p.find(1, 1)
    while idx != -1:
        p = 2 * idx + 1
        # open the window segment [x0, p-1] with D4 as of x0
        if seg_start is None and p > x0:
            seg_start = x0
        # close sign segment [seg_start, p-1] before D4 changes at p
        if seg_start is not None and p > seg_start:
            w = p - seg_start
            if d4 > 0:
                pos_weight += w
            elif d4 < 0:
                neg_weight += w
            else:
                zero_weight += w
        pi += 1
        if p % 4 == 3:
            d4 += 1
        elif p % 4 == 1:
            d4 -= 1
        if p % 3 == 2:
            d3 += 1
        elif p % 3 == 1:
            d3 -= 1
        gap = p - prev
        if gap == 2:
            twins += 1
        if gap > max_gap:
            max_gap, max_gap_at = gap, prev
        if p <= 10_000_000 and gap > max_gap_1e7:
            max_gap_1e7 = gap
        if d4 < 0 and first_negative is None:
            first_negative = p
        prev = p
        if p > x0:
            seg_start = p
        idx = is_p.find(1, idx + 1)
    if seg_start is not None:
        w = limit - seg_start + 1
        if d4 > 0:
            pos_weight += w
        elif d4 < 0:
            neg_weight += w
        else:
            zero_weight += w
    total_w = pos_weight + neg_weight + zero_weight
    return {
        "limit": limit, "pi": pi, "d4": d4, "d3": d3, "twins": twins,
        "max_gap": max_gap, "max_gap_at": max_gap_at,
        "max_gap_1e7": max_gap_1e7, "first_negative": first_negative,
        "pos_frac": pos_weight / total_w if total_w else None,
        "neg_frac": neg_weight / total_w if total_w else None,
        "zero_frac": zero_weight / total_w if total_w else None,
        "window": total_w,
    }


def main():
    r = analyze(N, X0)
    logn = math.log(N)
    print(f"N={N} pi={r['pi']} pi/(N/logN)={r['pi'] / (N / logn):.4f}")
    print(f"D4={r['d4']} scale sqrt(N)/logN={math.sqrt(N)/logn:.1f} "
          f"coin_sd=sqrt(pi)={math.sqrt(r['pi']):.1f}")
    print(f"D3={r['d3']}")
    print(f"sign occupancy x in [{X0},{N}]: pos={r['pos_frac']:.5f} "
          f"neg={r['neg_frac']:.5f} zero={r['zero_frac']:.5f} "
          f"window={r['window']}")
    print(f"first x with D4<0: {r['first_negative']}")
    print(f"max_gap(<={N})={r['max_gap']} after p={r['max_gap_at']} "
          f"ratio_to_logN2={r['max_gap'] / logn**2:.3f}")
    print(f"max_gap(<=1e7)={r['max_gap_1e7']} "
          f"ratio_to_log2={r['max_gap_1e7'] / math.log(1e7)**2:.3f}")
    hl = 2 * 0.6601618158 * N / logn**2
    print(f"twins={r['twins']} HL_point={hl:.0f} ratio={r['twins']/hl:.3f}")


if __name__ == "__main__":
    main()
