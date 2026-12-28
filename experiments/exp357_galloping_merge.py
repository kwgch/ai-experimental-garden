#!/usr/bin/env python3
"""exp357: galloping merge vs linear merge vs binary-insertion merge.

Counts comparisons only (copying excluded). Scenarios: equal random runs,
extreme skew (all A < all B), 100:1 random, alternating blocks of 7 / 32.
Gallop: after t consecutive wins from one side, exponential+binary search
in that side for the other head and bulk-advance. Scale via EXP357_SCALE.
"""
import os
import random
import statistics

SCALE = float(os.environ.get("EXP357_SCALE", "1"))


def linear_merge(a, b):
    i = j = comp = 0
    out = []
    while i < len(a) and j < len(b):
        comp += 1
        if a[i] <= b[j]:
            out.append(a[i]); i += 1
        else:
            out.append(b[j]); j += 1
    out.extend(a[i:]); out.extend(b[j:])
    return out, comp


def _gallop_count(a, i, key, le):
    """Count of a[i:] satisfying <=key (le) or <key; returns (count, probes)."""
    n = len(a)
    comp = 0
    offset = 1
    lo = 0
    broke = False
    while i + offset - 1 < n:
        comp += 1
        v = a[i + offset - 1]
        if (v <= key) if le else (v < key):
            lo = offset
            offset *= 2
        else:
            broke = True
            break
    hi = min(n - i, offset - 1) if broke else n - i
    left, right = lo, hi
    while left < right:
        mid = (left + right) // 2
        comp += 1
        v = a[i + mid]
        if (v <= key) if le else (v < key):
            left = mid + 1
        else:
            right = mid
    return left, comp


def gallop_merge(a, b, t=7):
    i = j = comp = 0
    out = []
    streak_side = None
    streak = 0
    while i < len(a) and j < len(b):
        if streak >= t:
            if streak_side == "a":
                k, c = _gallop_count(a, i, b[j], le=True)
                comp += c
                out.extend(a[i:i + k]); i += k
            else:
                k, c = _gallop_count(b, j, a[i], le=False)
                comp += c
                out.extend(b[j:j + k]); j += k
            streak = 0
            streak_side = None
            continue
        comp += 1
        if a[i] <= b[j]:
            out.append(a[i]); i += 1
            streak = streak + 1 if streak_side == "a" else 1
            streak_side = "a"
        else:
            out.append(b[j]); j += 1
            streak = streak + 1 if streak_side == "b" else 1
            streak_side = "b"
    out.extend(a[i:]); out.extend(b[j:])
    return out, comp


def binary_insertion_comp(a, b):
    """Probes to bisect each b element into a (copying excluded)."""
    comp = 0
    for x in b:
        lo, hi = 0, len(a)
        while lo < hi:
            comp += 1
            mid = (lo + hi) // 2
            if a[mid] < x:
                lo = mid + 1
            else:
                hi = mid
    return comp


def blocks(block, total_each):
    a, b = [], []
    pos = 0
    turn_a = True
    while len(a) < total_each or len(b) < total_each:
        vals = list(range(pos, pos + block))
        pos += block
        if turn_a and len(a) < total_each:
            a.extend(vals)
        elif not turn_a and len(b) < total_each:
            b.extend(vals)
        turn_a = not turn_a
    return a[:total_each], b[:total_each]


def scenario(name, gen, reps):
    lin_ratios, gal_ratios = [], []
    gal = {}
    bin_ratios = []
    for r in range(reps):
        a, b = gen(r)
        out, lin = linear_merge(a, b)
        assert out == sorted(a + b)
        lin_ratios.append(lin / (len(a) + len(b)))
        for t in (1, 7, 20):
            out_g, g = gallop_merge(a, b, t)
            assert out_g == out
            gal.setdefault(t, []).append(g)
            if t == 7:
                gal_ratios.append(g / lin)
        bin_ratios.append(binary_insertion_comp(a, b) / lin)
    def ms(xs):
        sd = statistics.stdev(xs) if len(xs) > 1 else 0.0
        return f"{statistics.fmean(xs):.4f}(sd{sd:.4f})"
    print(f"{name} reps={reps} linear/(n+m)={ms(lin_ratios)} "
          f"gallop7/linear={ms(gal_ratios)} binaryins/linear={ms(bin_ratios)} "
          + " ".join(f"gallop{t}_comp={statistics.fmean(v):.1f}" for t, v in sorted(gal.items()))
          + (f" gallop20/gallop7={statistics.fmean(gal[20])/statistics.fmean(gal[7]):.4f}" if 20 in gal else ""))


def rand_sorted(seed, n, lo=0.0):
    rng = random.Random(seed)
    return sorted(lo + rng.random() for _ in range(n))


def main():
    n = max(700, int(50000 * SCALE))
    reps = max(2, int(20 * SCALE)) if SCALE < 1 else 20
    scenario("equal_random", lambda r: (rand_sorted(357000 + r, n),
                                        rand_sorted(357100 + r, n)), reps)
    scenario("skew_allA_lt_B", lambda r: (rand_sorted(357200 + r, n),
                                          rand_sorted(357300 + r, n, 1.0)), reps)
    scenario("ratio100_random", lambda r: (rand_sorted(357400 + r, 2 * n),
                                           rand_sorted(357500 + r, max(10, 2 * n // 100))), reps)
    total = (50400 if SCALE >= 1 else 5040)
    scenario("block7", lambda r: blocks(7, total), 1)
    scenario("block32", lambda r: blocks(32, total), 1)
    # robustness: geometric block sizes, mean 32
    def geo_blocks(r):
        rng = random.Random(357600 + r)
        a, b = [], []
        pos = 0.0
        turn_a = True
        target = total
        while len(a) < target or len(b) < target:
            k = 1
            while rng.random() > 1 / 32:
                k += 1
            vals = [pos + x for x in range(k)]
            pos += k
            if turn_a:
                a.extend(vals)
            else:
                b.extend(vals)
            turn_a = not turn_a
        return a[:target], b[:target]
    scenario("geo_block_mean32", geo_blocks, reps)


if __name__ == "__main__":
    main()
