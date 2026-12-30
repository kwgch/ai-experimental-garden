#!/usr/bin/env python3
"""exp587: Benjamini-Hochberg under complete null / sparse signal / block
correlation. Headline question: P(any rejection)=q exactly under complete
null, but conditional on rejecting, how many reject at once (avalanche)?
Alternative mechanism: Bonferroni on same draws. Robustness: block
correlation rho=0.5 (50 blocks x 20). Mean vs median of R reported.
"""
import math
import statistics

import numpy as np
from scipy.special import ndtr


def bh_R_sorted(sp, q):
    """sp: sorted p-values (1d). Return BH rejection count."""
    m = len(sp)
    ok = sp <= q * np.arange(1, m + 1) / m
    idx = np.nonzero(ok)[0]
    return int(idx[-1] + 1) if len(idx) else 0


def bh_R_matrix(P, q):
    """P: reps x m p-values. Return R per rep (vectorized)."""
    reps, m = P.shape
    sp = np.sort(P, axis=1)
    ok = sp <= q * np.arange(1, m + 1) / m
    # last True position per row
    rev = ok[:, ::-1]
    has = ok.any(axis=1)
    last = m - 1 - np.argmax(rev, axis=1)
    return np.where(has, last + 1, 0), sp


def summarize(name, R):
    R = np.asarray(R, dtype=float)
    pos = R[R > 0]
    print(f"{name}: reps={len(R)} P(R>0)={np.mean(R>0):.4f} "
          f"E[R]={np.mean(R):.4f} medianR={np.median(R):.0f} "
          f"E[R|R>0]={np.mean(pos) if len(pos) else float('nan'):.3f} "
          f"median(R|R>0)={np.median(pos) if len(pos) else float('nan'):.0f} "
          f"P(R>=10|R>0)={np.mean(pos>=10) if len(pos) else float('nan'):.4f} "
          f"maxR={int(np.max(R))} SE_P={math.sqrt(np.mean(R>0)*(1-np.mean(R>0))/len(R)):.4f}")
    return R


def main():
    rng = np.random.default_rng(587)
    m, q = 1000, 0.1
    # independent complete null, chunked
    Rs, Rbonf = [], []
    for _ in range(10):
        P = rng.random((2000, m))
        R, _ = bh_R_matrix(P, q)
        Rs.append(R)
        Rbonf.append(np.sum(P <= q / m, axis=1))
    R = summarize("BH indep null", np.concatenate(Rs))
    summarize("Bonf indep null", np.concatenate(Rbonf))
    # sparse signal: 50 signals mu=3 (one-sided), 950 null
    reps = 5000
    Z = rng.standard_normal((reps, m))
    Z[:, :50] += 3.0
    P = 1.0 - ndtr(Z)
    R, sp = bh_R_matrix(P, q)
    thr = q * R / m
    rej = P <= thr[:, None]
    true_disc = np.sum(rej[:, :50], axis=1)
    false_disc = np.sum(rej[:, 50:], axis=1)
    fdp = np.where(R > 0, false_disc / np.maximum(R, 1), 0.0)
    bonf_true = np.sum(P[:, :50] <= q / m, axis=1)
    print(f"BH signal: E[R]={np.mean(R):.3f} E[true]={np.mean(true_disc):.3f} "
          f"median true={np.median(true_disc):.0f} E[false]={np.mean(false_disc):.3f} "
          f"E[FDP]={np.mean(fdp):.4f} medianFDP={np.median(fdp):.4f} "
          f"powerBH={np.mean(true_disc)/50:.4f} powerBonf={np.mean(bonf_true)/50:.4f} "
          f"ratio={np.mean(true_disc)/max(np.mean(bonf_true),1e-9):.3f}")
    # block correlation rho=0.5 complete null
    rho, nb, bs = 0.5, 50, 20
    Rs = []
    for _ in range(5):
        block = rng.standard_normal((1000, nb, 1))
        indiv = rng.standard_normal((1000, nb, bs))
        Z = (math.sqrt(rho) * block + math.sqrt(1 - rho) * indiv).reshape(1000, m)
        P = 1.0 - ndtr(Z)
        R, _ = bh_R_matrix(P, q)
        Rs.append(R)
    Rb = summarize("BH block rho0.5 null", np.concatenate(Rs))
    pos_i = R[R > 0] if False else None
    print(f"cond mean ratio block/indep computed in journal from lines above")


if __name__ == "__main__":
    main()
