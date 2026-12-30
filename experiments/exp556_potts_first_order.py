"""exp556: Potts first-order return at q=10, pseudo-continuous q=5.

Checkerboard Metropolis, batched replicas (numpy). Ordered vs random init
at beta_c = ln(1+sqrt(q)); plateau energy separation in second half and
midpoint-crossing fraction. q=3 control, q=10 L=48 robustness.
"""
import math
import sys
import time

import numpy as np


def run(q, L, beta, n_rep, n_sweeps, seed, init):
    rng = np.random.default_rng(seed)
    if init == "ordered":
        s = np.zeros((n_rep, L, L), dtype=np.int64)
    elif init == "mixed":  # first half ordered, second half random
        s = rng.integers(0, q, size=(n_rep, L, L))
        s[:n_rep // 2] = 0
    else:
        s = rng.integers(0, q, size=(n_rep, L, L))
    yy, xx = np.mgrid[0:L, 0:L]
    checker = ((xx + yy) % 2 == 0)
    accept_table = np.exp(-beta * np.arange(-4, 5))  # dE = n_old - n_new
    accept_table = np.minimum(1.0, accept_table)
    e_hist = []
    measure_every = 25
    for sweep in range(n_sweeps):
        for parity in (True, False):
            prop = rng.integers(0, q - 1, size=s.shape)
            prop = prop + (prop >= s)
            n_old = ((np.roll(s, 1, 1) == s).astype(np.int64) +
                     (np.roll(s, -1, 1) == s) + (np.roll(s, 1, 2) == s) +
                     (np.roll(s, -1, 2) == s))
            n_new = ((np.roll(s, 1, 1) == prop).astype(np.int64) +
                     (np.roll(s, -1, 1) == prop) + (np.roll(s, 1, 2) == prop) +
                     (np.roll(s, -1, 2) == prop))
            dE = n_old - n_new
            p_acc = accept_table[dE + 4]
            mask = (checker == parity) & (rng.random(s.shape) < p_acc)
            s = np.where(mask, prop, s)
        if (sweep + 1) % measure_every == 0:
            sat = ((np.roll(s, -1, 1) == s).sum(axis=(1, 2)) +
                   (np.roll(s, -1, 2) == s).sum(axis=(1, 2)))
            e_hist.append(-sat / (L * L))
    return np.array(e_hist)  # (n_meas, n_rep)


def analyze(q, L, n_rep, n_sweeps, seed0):
    beta_c = math.log(1 + math.sqrt(q))
    t0 = time.time()
    e_both = run(q, L, beta_c, 2 * n_rep, n_sweeps, seed0, "mixed")
    e_ord, e_dis = e_both[:, :n_rep], e_both[:, n_rep:]
    half = len(e_ord) // 2
    plat_ord = e_ord[half:].mean(axis=0)
    plat_dis = e_dis[half:].mean(axis=0)
    sep = plat_dis.mean() - plat_ord.mean()
    sep_se = math.hypot(plat_dis.std(ddof=1), plat_ord.std(ddof=1)) / math.sqrt(n_rep)
    # early plateau (first quarter after 10% ) for midpoint definition
    q1 = slice(len(e_ord) // 10, len(e_ord) // 4)
    mid = 0.5 * (e_ord[q1].mean() + e_dis[q1].mean())
    crossed_ord = (plat_ord > mid).mean()
    crossed_dis = (plat_dis < mid).mean()
    cross = 0.5 * (crossed_ord + crossed_dis)
    print(f"q={q} L={L} beta_c={beta_c:.5f} e_ord={plat_ord.mean():.4f}"
          f"(sd {plat_ord.std(ddof=1):.4f}) e_dis={plat_dis.mean():.4f}"
          f"(sd {plat_dis.std(ddof=1):.4f}) sep={sep:.4f}+-{sep_se:.4f} "
          f"mid={mid:.4f} cross_ord={crossed_ord:.2f} cross_dis={crossed_dis:.2f} "
          f"cross={cross:.2f} early_sep={e_dis[q1].mean()-e_ord[q1].mean():.4f} "
          f"{time.time()-t0:.1f}s", flush=True)
    # trajectory means at fractions
    for frac in (0.05, 0.25, 0.5, 0.75, 1.0):
        i = min(len(e_ord) - 1, int(frac * len(e_ord)))
        print(f"  t_frac={frac}: e_ord={e_ord[i].mean():.4f} "
              f"e_dis={e_dis[i].mean():.4f}")
    return sep, cross


def main():
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    sweeps = int(15000 * scale)
    for q in (3, 5, 10):
        analyze(q, 32, 16, sweeps, 556000 + q * 10)
    analyze(10, 48, 16, int(10000 * scale), 556500)


if __name__ == "__main__":
    main()
