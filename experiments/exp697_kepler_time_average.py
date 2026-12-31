#!/usr/bin/env python3
"""exp697: Kepler orbit time-average vs angle-average distance (a=1).

Time weighting: r = 1 - e cos E, dt proportional to (1 - e cos E) dE.
Angle-uniform alternative: r(theta) = (1-e^2)/(1+e cos theta).
Independent cross-check: uniform mean-anomaly grid, solve Kepler's
equation M = E - e sin E by Newton, then plain (unweighted) stats.
"""
import math
import statistics


def weighted_median(pairs):
    pairs = sorted(pairs)
    total = sum(w for _, w in pairs)
    acc = 0.0
    for v, w in pairs:
        acc += w
        if acc >= total / 2:
            return v
    return pairs[-1][0]


def time_stats(e, n=200000):
    pairs = []
    for i in range(n):
        E = 2 * math.pi * (i + 0.5) / n
        r = 1 - e * math.cos(E)
        pairs.append((r, r))  # weight = dt factor = r (a=1)
    tw = sum(w for _, w in pairs)
    mean = sum(r * w for r, w in pairs) / tw
    inv = sum(w / r for r, w in pairs) / tw
    frac_gt1 = sum(w for r, w in pairs if r > 1) / tw
    frac_lt_half = sum(w for r, w in pairs if r < 0.5) / tw
    return {
        "mean": mean, "median": weighted_median(pairs), "inv_mean": inv,
        "frac_r_gt_1": frac_gt1, "frac_r_lt_half": frac_lt_half,
        "rmin": 1 - e, "rmax": 1 + e,
        "ang_speed_ratio": ((1 + e) / (1 - e)) ** 2 if e < 1 else float("inf"),
    }


def angle_stats(e, n=200000):
    rs = []
    for i in range(n):
        th = 2 * math.pi * (i + 0.5) / n
        rs.append((1 - e * e) / (1 + e * math.cos(th)))
    return {
        "mean": statistics.fmean(rs), "median": statistics.median(rs),
        "inv_mean": statistics.fmean([1 / r for r in rs]),
        "frac_r_gt_1": sum(1 for r in rs if r > 1) / n,
        "frac_r_lt_half": sum(1 for r in rs if r < 0.5) / n,
    }


def solve_kepler(M, e):
    E = M if e < 0.8 else math.pi
    for _ in range(60):
        f = E - e * math.sin(E) - M
        E -= f / (1 - e * math.cos(E))
        if abs(f) < 1e-14:
            break
    return E


def time_stats_newton(e, n=20001):
    rs = []
    for i in range(n):
        M = 2 * math.pi * i / n
        E = solve_kepler(M, e)
        rs.append(1 - e * math.cos(E))
    return {
        "mean": statistics.fmean(rs), "median": statistics.median(rs),
        "frac_r_gt_1": sum(1 for r in rs if r > 1) / n,
        "frac_r_lt_half": sum(1 for r in rs if r < 0.5) / n,
    }


def main():
    for e in (0.0, 0.6, 0.9):
        t = time_stats(e)
        a = angle_stats(e)
        nw = time_stats_newton(e)
        print(f"e={e} TIME  mean={t['mean']:.6f} median={t['median']:.6f} "
              f"<1/r>={t['inv_mean']:.6f} frac_r>1={t['frac_r_gt_1']:.6f} "
              f"frac_r<0.5={t['frac_r_lt_half']:.6f} "
              f"ang_speed_ratio={t['ang_speed_ratio']:.4f}")
        print(f"e={e} ANGLE mean={a['mean']:.6f} median={a['median']:.6f} "
              f"<1/r>={a['inv_mean']:.6f} frac_r>1={a['frac_r_gt_1']:.6f} "
              f"frac_r<0.5={a['frac_r_lt_half']:.6f}")
        print(f"e={e} NEWTON mean={nw['mean']:.6f} median={nw['median']:.6f} "
              f"frac_r>1={nw['frac_r_gt_1']:.6f} "
              f"frac_r<0.5={nw['frac_r_lt_half']:.6f}")


if __name__ == "__main__":
    main()
