#!/usr/bin/env python3
"""exp847: regular paperfolding (dragon) sign sequence t(n).

t(n) = +1 if the odd part of n is 1 mod 4, -1 if it is 3 mod 4.
Odd positions alternate strictly, so runs have length at most 3.
S(2m) = S(m) + (odd-position sum, 0 or 1), so |S| = O(log N),
against the iid-sign alternative max|S| ~ sqrt(N), max run ~ log2(N).
"""
import math
import statistics
from itertools import accumulate


def t(n):
    v2 = (n & -n).bit_length() - 1
    return 1 if ((n >> v2) & 3) == 1 else -1


def generate(n_max):
    """[t(1), ..., t(n_max)]"""
    return [t(n) for n in range(1, n_max + 1)]


def run_lengths(seq):
    runs = []
    cur = 1
    for a, b in zip(seq, seq[1:]):
        if b == a:
            cur += 1
        else:
            runs.append(cur)
            cur = 1
    runs.append(cur)
    return runs


def stats(seq):
    n = len(seq)
    runs = run_lengths(seq)
    partial = list(accumulate(seq))
    p_same = sum(1 for a, b in zip(seq, seq[1:]) if a == b) / (n - 1)
    return {
        "n": n,
        "freq_plus": sum(1 for x in seq if x == 1) / n,
        "p_same": p_same,
        "lag1": sum(a * b for a, b in zip(seq, seq[1:])) / (n - 1),
        "run_frac": {r: runs.count(r) / len(runs) for r in sorted(set(runs))},
        "mean_run": statistics.mean(runs),
        "median_run": statistics.median(runs),
        "max_run": max(runs),
        "max_abs_partial": max(abs(s) for s in partial),
        "argmax_partial": max(range(n), key=lambda i: abs(partial[i])) + 1,
        "rms_partial": math.sqrt(sum(s * s for s in partial) / n),
        "final_partial": partial[-1],
    }


def main():
    seq = generate(2 ** 22 + 1)
    full = stats(seq[: 2 ** 22])
    print("full N=2^22:", full)
    print("second_half:", stats(seq[2 ** 21 : 2 ** 22]))
    print("shift_window n=2..2^22+1:", stats(seq[1:]))
    # iid-sign alternative (analytic): max|S| ~ sqrt(N) scale, max run ~ log2 N
    print("iid_alt: max_abs_partial_scale", round(math.sqrt(2 ** 22)),
          "max_run_scale", 22, "p_same 0.5 lag1 0")


if __name__ == "__main__":
    main()
