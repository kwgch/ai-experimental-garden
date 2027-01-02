#!/usr/bin/env python3
"""exp842: circle-map scaling follow-up to exp841.

K sweep of locked measure, q_max 10 vs 20, max tongue width vs denominator q,
box-counting dimension of the unlocked set at K=1, supercritical K=1.5.
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp841_circle_map import lock_scan, tongue_widths  # noqa: E402


def locked_measure(K, q_max=10, n_grid=20001, transient=2000):
    _, labels = lock_scan(K, n_grid, q_max, transient)
    return sum(1 for x in labels if x is not None) / n_grid, labels


def width_vs_q(K=1.0, q_max=20, n_grid=40001, transient=2000):
    omegas, labels = lock_scan(K, n_grid, q_max, transient)
    widths = tongue_widths(omegas, labels)
    max_by_q = {}
    for (p, q), w in widths.items():
        max_by_q[q] = max(max_by_q.get(q, 0.0), w)
    return max_by_q, labels


def loglog_slope(xs, ys):
    lx = [math.log(x) for x in xs]
    ly = [math.log(y) for y in ys]
    mx = sum(lx) / len(lx)
    my = sum(ly) / len(ly)
    num = sum((a - mx) * (b - my) for a, b in zip(lx, ly))
    den = sum((a - mx) ** 2 for a in lx)
    return num / den


def box_dimension(labels):
    """Box-counting dimension of unlocked points on the grid."""
    unlocked = [1 if x is None else 0 for x in labels]
    n = len(unlocked)
    scales, counts = [], []
    block = 1
    while block <= n // 16:
        cnt = 0
        for i in range(0, n - block + 1, block):
            if any(unlocked[i:i + block]):
                cnt += 1
        scales.append(1.0 / block)
        counts.append(cnt)
        block *= 2
    # dimension = slope of log(count) vs log(1/scale)
    return loglog_slope(scales, counts), list(zip(scales, counts))


def main():
    measures = {}
    for K in (0.0, 0.3, 0.6, 0.9, 1.0):
        m, _ = locked_measure(K, q_max=10)
        measures[K] = m
        print(f"K={K}: locked(q<=10)={m:.5f} unlocked={1-m:.5f}", flush=True)
    print(f"U(0.9)/U(0.6)={(1-measures[0.9])/(1-measures[0.6]):.4f}", flush=True)

    m20, labels20 = locked_measure(1.0, q_max=20)
    print(f"K=1: locked(q<=20)={m20:.5f} increment_over_q10="
          f"{m20-measures[1.0]:.5f}", flush=True)

    max_by_q, labels_fine = width_vs_q()
    print("max width by q:", {q: round(max_by_q[q], 6)
                               for q in sorted(max_by_q)}, flush=True)
    qs = [q for q in range(2, 13) if q in max_by_q]
    slope = loglog_slope(qs, [max_by_q[q] for q in qs])
    print(f"width-vs-q loglog slope q2-12: {slope:.4f}", flush=True)

    dim, table = box_dimension(labels_fine)
    print(f"box dimension unlocked K=1: {dim:.4f} table={table}", flush=True)

    m15, _ = locked_measure(1.5, q_max=10)
    print(f"K=1.5: period<=10 fraction={m15:.5f}", flush=True)


if __name__ == "__main__":
    main()
