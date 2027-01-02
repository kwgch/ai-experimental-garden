#!/usr/bin/env python3
"""exp848: paperfolding scaling and dyadic-lag autocorrelation.

rho_2 = (-1 + rho_1)/2 (odd positions flip, even positions reduce to lag1).
For lag 2^k, k>=2: odd positions keep sign, even positions reduce to
lag 2^(k-1), so rho = (1 + rho_prev)/2 -> 1.
"""
from itertools import accumulate


def t(n):
    v2 = (n & -n).bit_length() - 1
    return 1 if ((n >> v2) & 3) == 1 else -1


def generate(n_max):
    return [t(n) for n in range(1, n_max + 1)]


def lag_corr(seq, lag):
    pairs = len(seq) - lag
    return sum(seq[i] * seq[i + lag] for i in range(pairs)) / pairs


def scaling(seq, ks=range(10, 25)):
    partial = list(accumulate(seq))
    out = {}
    for k in ks:
        n = 2 ** k
        runs = []
        cur = 1
        for a, b in zip(seq[:n], seq[1:n]):
            if b == a:
                cur += 1
            else:
                runs.append(cur)
                cur = 1
        runs.append(cur)
        out[k] = {
            "max_abs_partial": max(abs(s) for s in partial[:n]),
            "S_dyadic": partial[n - 1],
            "max_run": max(runs),
            "run_frac": {r: runs.count(r) / len(runs) for r in sorted(set(runs))},
        }
    return out


def main():
    seq = generate(2 ** 24)
    base = seq[: 2 ** 22]
    for lag in (1, 2, 4, 8, 16, 32, 64):
        print(f"lag{lag} rho={lag_corr(base, lag):.6f}")
    for k, row in scaling(seq).items():
        print(f"k={k} max_abs_partial={row['max_abs_partial']} "
              f"S_dyadic={row['S_dyadic']} max_run={row['max_run']} "
              f"run_frac={ {r: round(v, 6) for r, v in row['run_frac'].items()} }")


if __name__ == "__main__":
    main()
