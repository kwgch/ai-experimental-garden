#!/usr/bin/env python3
"""exp822 (follow-up of exp821): Sicherman-type dice generalized --
three 6-sided dice, and pairs of n-sided dice for n=4..9, by exact
backtracking on ascending convolution equations. Exact counts, no noise.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp821_sicherman_dice import (find_pairs_backtrack, mean_var,
                                   sum_counts)


def find_triples():
    """Ordered triples of 6-face dice (faces>=1) with standard 3-dice sum
    law. a1=b1=c1=1; at sum s, a_{s-2}+b_{s-2}+c_{s-2} = t_s - known."""
    target = sum_counts([list(range(1, 7))] * 3)
    sols = []
    cnt = [[0] * 18 for _ in range(3)]
    for d in range(3):
        cnt[d][1] = 1

    def rec(s, used):
        if s > 18:
            if used == (6, 6, 6):
                dice = [[f for f in range(1, 18) for _ in range(cnt[d][f])]
                        for d in range(3)]
                if sum_counts(dice) == target:
                    sols.append(dice)
            return
        # known: triples of faces summing to s with each face <= s-3
        # (faces s-2 pair with 1+1 and are the unknowns)
        known = 0
        for i in range(1, s - 2):
            for j in range(1, s - 2):
                k = s - i - j
                if 1 <= k <= s - 3:
                    known += cnt[0][i] * cnt[1][j] * cnt[2][k]
        r = target[s] - known
        if r < 0:
            return
        for x in range(r + 1):
            for y in range(r - x + 1):
                z = r - x - y
                if used[0] + x > 6 or used[1] + y > 6 or used[2] + z > 6:
                    continue
                cnt[0][s - 2], cnt[1][s - 2], cnt[2][s - 2] = x, y, z
                rec(s + 1, (used[0] + x, used[1] + y, used[2] + z))
                cnt[0][s - 2] = cnt[1][s - 2] = cnt[2][s - 2] = 0

    rec(4, (1, 1, 1))
    return sols


def main():
    triples = find_triples()
    print(f"ordered triples (3x 6-sided): {len(triples)}")
    kinds = {}
    for dice in triples:
        key = tuple(sorted(tuple(d) for d in dice))
        kinds.setdefault(key, 0)
        kinds[key] += 1
    for key, c in sorted(kinds.items()):
        print(f"  x{c}: {list(key)}")
    uniq_dice = sorted({tuple(d) for dice in triples for d in dice})
    print("distinct dice appearing, with mean/var/max:")
    for d in uniq_dice:
        m, v = mean_var(list(d))
        print(f"  {list(d)} mean={float(m)} var={v}={float(v):.4f} max={max(d)}")

    for n in range(4, 10):
        sols = find_pairs_backtrack(n)
        std = list(range(1, n + 1))
        nonstd = [(a, b) for a, b in sols if a != std or b != std]
        maxface = max((max(a + b) for a, b in sols), default=None)
        means = sorted({float(mean_var(a)[0]) for a, b in sols})
        print(f"n={n}: ordered pairs={len(sols)} nonstandard={len(nonstd)} "
              f"max face={maxface} die means present={means}")
        for a, b in nonstd:
            print(f"    A={a} B={b}")


if __name__ == "__main__":
    main()
