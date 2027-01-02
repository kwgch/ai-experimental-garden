#!/usr/bin/env python3
"""exp841: critical circle map devil's staircase.

theta_{n+1} = theta_n + Omega - (K/2pi) sin(2pi theta_n), Omega in [-0.5, 0.5].
Lock detection: after transient, minimal q<=q_max with |theta_q-theta_0-p|<tol.
Alternative mechanism K=0 (pure rotation), robustness K=0.5.
"""
import math
import statistics

import numpy as np


def lock_scan(K, n_grid=20001, q_max=10, transient=2000, tol=1e-7):
    """Return (omegas, labels) where label=(p,q) or None if not locked."""
    omegas = np.linspace(-0.5, 0.5, n_grid)
    theta = np.zeros(n_grid)
    coeff = K / (2.0 * math.pi)
    for _ in range(transient):
        theta = theta + omegas - coeff * np.sin(2.0 * math.pi * theta)
    history = [theta.copy()]
    for _ in range(q_max):
        theta = theta + omegas - coeff * np.sin(2.0 * math.pi * theta)
        history.append(theta.copy())
    labels = [None] * n_grid
    base = history[0]
    for q in range(1, q_max + 1):
        diff = history[q] - base
        p = np.round(diff)
        hit = np.abs(diff - p) < tol
        for i in np.nonzero(hit)[0]:
            if labels[i] is None:
                labels[i] = (int(p[i]), q)
    return omegas, labels


def tongue_widths(omegas, labels):
    """Contiguous same-label interval widths (grid spacing units -> measure).

    The +/-1/2 tongues sit on the two domain edges and are one tongue
    periodically; merge their two pieces into a single width entry.
    """
    n = len(omegas)
    d = omegas[1] - omegas[0]
    widths = {}
    i = 0
    while i < n:
        if labels[i] is None:
            i += 1
            continue
        j = i
        while j + 1 < n and labels[j + 1] == labels[i]:
            j += 1
        widths.setdefault(labels[i], 0.0)
        widths[labels[i]] += (j - i + 1) * d
        i = j + 1
    if (-1, 2) in widths and (1, 2) in widths:
        widths[(1, 2)] += widths.pop((-1, 2))
    return widths


def summarize(K, n_grid=20001, q_max=10, transient=2000):
    omegas, labels = lock_scan(K, n_grid, q_max, transient)
    locked = sum(1 for x in labels if x is not None)
    widths = tongue_widths(omegas, labels)
    wlist = sorted(widths.values())
    q_le3 = sum(w for (p, q), w in widths.items() if q <= 3)
    total_w = sum(wlist)
    return {
        "K": K,
        "locked_measure": locked / n_grid,
        "n_tongues": len(widths),
        "width_0": widths.get((0, 1), 0.0),
        "width_half": widths.get((1, 2), 0.0),
        "width_mean": statistics.fmean(wlist) if wlist else 0.0,
        "width_median": statistics.median(wlist) if wlist else 0.0,
        "q_le3_share": (q_le3 / total_w) if total_w else 0.0,
        "widths": widths,
    }


def main():
    for K in (1.0, 0.0, 0.5):
        r = summarize(K)
        print(f"K={K}: locked={r['locked_measure']:.5f} tongues={r['n_tongues']} "
              f"width0={r['width_0']:.5f} width_half={r['width_half']:.5f} "
              f"mean={r['width_mean']:.6f} median={r['width_median']:.6f} "
              f"med/mean={(r['width_median']/r['width_mean'] if r['width_mean'] else 0):.4f} "
              f"q<=3share={r['q_le3_share']:.4f}", flush=True)
        top = sorted(r["widths"].items(), key=lambda kv: -kv[1])[:8]
        print("  top tongues:", [(f"{p}/{q}", round(w, 5)) for (p, q), w in top],
              flush=True)


if __name__ == "__main__":
    main()
