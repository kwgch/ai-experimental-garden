#!/usr/bin/env python3
"""exp821: Sicherman dice -- pairs of 6-sided dice (positive integer faces)
whose sum distribution equals that of two standard dice, found by exact
enumeration. Alternative mechanism: the standard pair itself. Robustness:
faces >= 0 allowed. Headline quantities are exact counts (no noise);
effect sizes are the head-to-head split and the variance ratio.
"""
from collections import Counter
from fractions import Fraction
from itertools import combinations_with_replacement


def sum_counts(dice):
    """dice: list of face lists -> Counter of sums."""
    c = Counter({0: 1})
    for d in dice:
        nxt = Counter()
        for s, k in c.items():
            for f in d:
                nxt[s + f] += k
        c = nxt
    return c


def mean_var(d):
    m = Fraction(sum(d), len(d))
    v = Fraction(sum(x * x for x in d), len(d)) - m * m
    return m, v


def head_to_head(a, b):
    w = sum(x > y for x in a for y in b)
    t = sum(x == y for x in a for y in b)
    return w, t, len(a) * len(b) - w - t


def find_pairs_bruteforce(n=6, lo=1):
    """All ordered pairs of n-face dice, faces in [lo, 2n-1+lo-1]... for
    lo=1 max face is 2n-1 (other die min >= 1, sum max 2n). For lo=0 the
    sum range is still 2..2n so max face 2n. Independent enumeration via
    polynomial deconvolution lookup."""
    hi = 2 * n - 1 if lo == 1 else 2 * n
    target = sum_counts([list(range(1, n + 1))] * 2)
    dice = [list(c) for c in combinations_with_replacement(range(lo, hi + 1), n)]
    by_faces = {tuple(d): d for d in dice}
    sols = []
    for a in dice:
        # solve B counts from convolution equations, degrees ascending
        ac = Counter(a)
        amin = min(a)
        b = {}
        ok = True
        for s in range(2, 2 * n + 1):
            d = s - amin
            known = sum(cnt * b.get(s - i, 0) for i, cnt in ac.items() if i != amin)
            rem = target[s] - known
            if rem % ac[amin] != 0:
                ok = False
                break
            b[d] = rem // ac[amin]
        if not ok:
            continue
        if any(v < 0 for v in b.values()) or sum(b.values()) != n:
            continue
        blist = sorted(f for f, v in b.items() for _ in range(v))
        if tuple(blist) in by_faces and sum_counts([a, blist]) == target:
            sols.append((a, blist))
    return sols


def find_pairs_backtrack(n):
    """Ordered pairs of n-sided dice (faces >= 1) with standard sum law,
    by ascending convolution equations: a1=b1=1 and at sum s,
    a_{s-1} + b_{s-1} = t_s - known. Independent of brute force."""
    target = sum_counts([list(range(1, n + 1))] * 2)
    sols = []
    a = [0] * (2 * n)  # index = face value
    b = [0] * (2 * n)
    a[1] = b[1] = 1

    def rec(s, used_a, used_b):
        if s > 2 * n:
            if used_a == n and used_b == n:
                fa = [f for f in range(1, 2 * n) for _ in range(a[f])]
                fb = [f for f in range(1, 2 * n) for _ in range(b[f])]
                if sum_counts([fa, fb]) == target:
                    sols.append((fa, fb))
            return
        known = sum(a[i] * b[s - i] for i in range(2, s - 1)
                    if 1 <= s - i < s - 1)
        # terms with a_{s-1} or b_{s-1} are the unknowns (times b1=a1=1);
        # known covers i=2..s-2 paired with b_{s-i}, s-i in 2..s-2
        r = target[s] - known
        if r < 0:
            return
        for x in range(r + 1):
            y = r - x
            if used_a + x > n or used_b + y > n:
                continue
            a[s - 1], b[s - 1] = x, y
            rec(s + 1, used_a + x, used_b + y)
            a[s - 1] = b[s - 1] = 0

    rec(3, 1, 1)
    return sols


def main():
    sols = find_pairs_bruteforce(6, lo=1)
    print(f"ordered pairs (faces>=1): {len(sols)}")
    for a, b in sols:
        print(f"  A={a} B={b}")
    unordered = {tuple(sorted((tuple(a), tuple(b)))) for a, b in sols}
    print(f"unordered pairs: {len(unordered)}")
    bt = find_pairs_backtrack(6)
    print(f"backtrack cross-check ordered pairs: {len(bt)} "
          f"match={sorted(map(str, bt)) == sorted(map(str, sols))}")

    std = list(range(1, 7))
    sich = [s for s in sols if s[0] != std][0]
    a, b = sich
    print(f"Sicherman A={a} B={b}")
    print(f"sum counts Sicherman: {sorted(sum_counts([a, b]).items())}")
    print(f"sum counts standard : {sorted(sum_counts([std, std]).items())}")
    print(f"P(sum>=10) both: "
          f"{sum(v for s, v in sum_counts([a, b]).items() if s >= 10)}/36")
    print(f"head-to-head A win/tie/B win: {head_to_head(a, b)} "
          f"(standard vs standard: {head_to_head(std, std)})")
    for name, d in (("A", a), ("B", b), ("std", std)):
        m, v = mean_var(d)
        print(f"{name}: mean={m}={float(m)} var={v}={float(v):.4f} "
              f"min={min(d)} max={max(d)} P(>=4)={sum(x >= 4 for x in d)}/6")
    ma, va = mean_var(a)
    mb, vb = mean_var(b)
    print(f"var ratio B/A = {float(vb / va):.4f}; sum mean={ma + mb} "
          f"sum var={va + vb}")
    sols0 = find_pairs_bruteforce(6, lo=0)
    print(f"ordered pairs (faces>=0): {len(sols0)}")
    for x, y in sols0:
        print(f"  A={x} B={y}")


if __name__ == "__main__":
    main()
