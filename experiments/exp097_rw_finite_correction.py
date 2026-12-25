#!/usr/bin/env python3
"""Follow-up 097 (Uncertainty 98): finite-N correction constants of 2D RW.

Exact computation, no Monte Carlo.  For simple 2D random walk let
  p_k = P(S_k = 0)            (p_{2n} = (C(2n,n)/4^n)^2, p_odd = 0)
  f_k = P(first return at k)
  u_k = P(no return in steps 1..k) = 1 - sum_{j<=k} f_j
Renewal: p = delta + f * p, so with P(z) = sum p_k z^k,
  sum f_k z^k = 1 - 1/P(z),   u_k = sum_{j<=k} q_j  where q = 1/P coeffs
(q_0 = 1, q_k = -f_k).  Also E[V_N] (distinct sites among S_0..S_N)
equals sum_{k=0}^N u_k by reversal: S_k is a new site iff the reversed
walk makes no return in k steps.

Note sum_{2n<=N} p_{2n} is the expected *number* of returns (~ln N/pi),
not the return probability; the renewal inversion is essential.
Series inversion by Newton iteration with FFT multiplication.
"""
import argparse
import json
import math

import numpy as np


def return_probs(N):
    """p_k(0) for k=0..N; zero for odd k."""
    p = np.zeros(N + 1)
    p[0] = 1.0
    a = 1.0  # a_n = C(2n,n)/4^n
    for n in range(1, N // 2 + 1):
        a *= (2 * n - 1) / (2 * n)
        p[2 * n] = a * a
    return p


def _mul_trunc(a, b, n):
    """First n coefficients of a*b via FFT."""
    size = 1
    while size < len(a) + len(b) - 1:
        size *= 2
    fa = np.fft.rfft(a, size)
    fb = np.fft.rfft(b, size)
    return np.fft.irfft(fa * fb, size)[:n]


def series_inverse(p, N):
    """Coefficients q_0..q_N of 1/P(z), P(z)=sum p_k z^k, p_0=1.

    Newton iteration: q <- q * (2 - P_trunc * q), doubling length.
    """
    q = np.array([1.0])
    length = 1
    while length <= N:
        new_len = min(2 * length, N + 1)
        pq = _mul_trunc(p[:new_len], q, new_len)
        pq[0] = 2.0 - pq[0]
        pq[1:] = -pq[1:]
        q = _mul_trunc(q, pq, new_len)
        length = new_len
    return q[:N + 1]


def exact_sums(N, checkpoints):
    p = return_probs(N)
    q = series_inverse(p, N)
    u = np.cumsum(q)                # u_k = P(no return by k)
    ev = np.cumsum(u)               # E[V_k]
    out = {}
    for c in checkpoints:
        out[c] = {
            "N": c,
            "F_return": float(1.0 - u[c]),
            "u_no_return": float(u[c]),
            "EV_over_N": float(ev[c] / c),
            "c_return": float(math.pi / u[c] - math.log(c)),
            "c_visit": float(math.pi * c / ev[c] - math.log(c)),
        }
        out[c]["c_diff"] = out[c]["c_return"] - out[c]["c_visit"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        res = exact_sums(2000, [100, 1000, 2000])
    else:
        res = exact_sums(10 ** 6, [10 ** 3, 10 ** 4, 10 ** 5, 10 ** 6])
    for c in sorted(res):
        print(json.dumps(res[c]))


if __name__ == "__main__":
    main()
