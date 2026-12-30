#!/usr/bin/env python3
"""exp588 (follow-up of 587): BH complete-null scaling in m, perfectly
negatively dependent equally-spaced p-values, and BY correction q/H_m.
Question: P(any)=q is m-invariant, but does conditional avalanche size
E[R|R>0] grow with m? Spacing construction is exact: R in {0,1}.
"""
import math

import numpy as np


def bh_R_matrix(P, q):
    reps, m = P.shape
    sp = np.sort(P, axis=1)
    ok = sp <= q * np.arange(1, m + 1) / m
    has = ok.any(axis=1)
    last = m - 1 - np.argmax(ok[:, ::-1], axis=1)
    return np.where(has, last + 1, 0)


def summarize(name, R):
    R = np.asarray(R, dtype=float)
    pos = R[R > 0]
    print(f"{name}: reps={len(R)} P(R>0)={np.mean(R>0):.4f} "
          f"E[R]={np.mean(R):.4f} E[R|R>0]={np.mean(pos) if len(pos) else float('nan'):.3f} "
          f"median(R|R>0)={np.median(pos) if len(pos) else float('nan'):.0f} "
          f"P(R>=10|R>0)={np.mean(pos>=10) if len(pos) else float('nan'):.4f} "
          f"maxR={int(np.max(R))}")
    return float(np.mean(pos)) if len(pos) else float("nan")


def main():
    rng = np.random.default_rng(588)
    q = 0.1
    cond = {}
    for m, reps in [(100, 20000), (1000, 20000), (10000, 4000)]:
        Rs = []
        chunk = max(1, 2_000_000 // m)
        done = 0
        while done < reps:
            c = min(chunk, reps - done)
            Rs.append(bh_R_matrix(rng.random((c, m)), q))
            done += c
        cond[m] = summarize(f"BH null m={m}", np.concatenate(Rs))
    print(f"cond mean ratio m10000/m100={cond[10000]/cond[100]:.3f} "
          f"m1000/m100={cond[1000]/cond[100]:.3f}")
    # equally spaced negative dependence
    m, reps = 1000, 20000
    u = rng.random(reps)
    P = (u[:, None] + np.arange(m)[None, :] / m) % 1.0
    R = bh_R_matrix(P, q)
    summarize("BH spacing m=1000", R)
    print(f"spacing R values: min={int(np.min(R))} max={int(np.max(R))}")
    # BY correction
    H = sum(1.0 / i for i in range(1, m + 1))
    Rs = [bh_R_matrix(rng.random((2000, m)), q / H) for _ in range(10)]
    summarize(f"BY null m=1000 H={H:.4f} qeff={q/H:.5f}", np.concatenate(Rs))


if __name__ == "__main__":
    main()
