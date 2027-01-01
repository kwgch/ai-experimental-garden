"""exp798 follow-up (transfer LxG): other conditionings + correction scaling."""
import math
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from exp797_derangement import (d, mean_cycles_cond, mean_longest,
                                prob_no_forbidden)


def sim_condition(n, reps, seed, keep):
    rng = random.Random(seed)
    kept_cycles, kept_long = [], []
    for _ in range(reps):
        perm = list(range(n))
        rng.shuffle(perm)
        seen = [False] * n
        lengths = []
        for i in range(n):
            if seen[i]:
                continue
            length, j = 0, i
            while not seen[j]:
                seen[j] = True
                j = perm[j]
                length += 1
            lengths.append(length)
        if keep(lengths):
            kept_cycles.append(len(lengths))
            kept_long.append(max(lengths))
    return len(kept_cycles) / reps, statistics.mean(kept_cycles), \
        statistics.mean(kept_long)


def main():
    n = 100
    Hn = sum(1 / k for k in range(1, n + 1))
    ml_all = mean_longest(n)
    print(f"n={n} H_n={Hn:.4f} E[longest]={ml_all:.4f} ({ml_all/n:.4f}/n)")
    cases = [
        ("no 2-cycles", frozenset({2}), math.exp(-0.5), Hn - 0.5),
        ("no cycles<=3", frozenset({1, 2, 3}), math.exp(-11 / 6), Hn - 11 / 6),
        ("derangement", frozenset({1}), math.exp(-1), Hn - 1),
    ]
    for name, forb, p_center, mean_center in cases:
        p = prob_no_forbidden(n, forb)
        mc = mean_cycles_cond(n, forb)
        ml = mean_longest(n, forb)
        print(f"{name}: exact P={p:.4f} (center {p_center:.4f}) "
              f"E[cycles|cond]={mc:.4f} (H_n-shift {mean_center:.4f}, "
              f"corr {mc-mean_center:+.4f}) E[longest|cond]={ml:.4f} "
              f"diff/n={(ml-ml_all)/n:+.5f}")
    # exactly one fixed point: mean = 1 + E[cycles of derangement of 99]
    mc1 = 1 + mean_cycles_cond(99)
    # longest: cycle of a distinguished fixed point removed; use DP on 99
    ml1 = mean_longest(99, frozenset({1}))
    print(f"exactly 1 fixed: E[cycles]={mc1:.4f} (H_100 {Hn:.4f}) "
          f"E[longest]={ml1:.4f} diff/n={(ml1-ml_all)/n:+.5f} "
          f"P(exactly1)={d(99):.4f}")
    # correction scaling
    for m in (10, 20, 50, 100, 200):
        Hm = sum(1 / k for k in range(1, m + 1))
        corr = mean_cycles_cond(m) - (Hm - 1)
        print(f"n={m} corr={corr:.5f} n*corr={m*corr:.4f}")
    # sim validation for no-2 and rough
    for name, keep in [("no2", lambda L: 2 not in L),
                       ("rough", lambda L: all(x > 3 for x in L))]:
        p, mc, ml = sim_condition(n, 60000, seed=798, keep=keep)
        print(f"sim {name}: P={p:.4f} E[cycles]={mc:.4f} E[longest]={ml:.4f}")


if __name__ == "__main__":
    main()
