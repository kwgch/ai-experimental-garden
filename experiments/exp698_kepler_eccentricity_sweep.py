#!/usr/bin/env python3
"""exp698: eccentricity sweep of Kepler time statistics (a=1), exp697 follow-up.

Flux = 1/r^2. Perihelion dwell: fraction with r < 2*(1-e) in time vs angle.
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


def sweep_row(e, n=400000):
    pairs = []       # (r, dt weight)
    flux_pairs = []  # (1/r^2, dt weight)
    thresh = 2 * (1 - e)
    for i in range(n):
        E = 2 * math.pi * (i + 0.5) / n
        r = 1 - e * math.cos(E)
        pairs.append((r, r))
        flux_pairs.append((1 / (r * r), r))
    tw = sum(w for _, w in pairs)
    mean = sum(r * w for r, w in pairs) / tw
    median = weighted_median(pairs)
    flux_mean = sum(f * w for f, w in flux_pairs) / tw
    flux_median = weighted_median(flux_pairs)
    inv_mean = sum(w / r for r, w in pairs) / tw
    frac_time_near = sum(w for r, w in pairs if r < thresh) / tw
    # angle-uniform counterparts
    rs = [(1 - e * e) / (1 + e * math.cos(2 * math.pi * (i + 0.5) / n))
          for i in range(n)]
    frac_angle_near = sum(1 for r in rs if r < thresh) / n
    angle_inv = statistics.fmean([1 / r for r in rs])
    return {
        "e": e, "mean": mean, "median": median, "gap": median - mean,
        "flux_mean": flux_mean, "flux_median": flux_median,
        "flux_ratio": flux_mean / flux_median,
        "inv_mean_time": inv_mean, "inv_mean_angle": angle_inv,
        "frac_time_near": frac_time_near, "frac_angle_near": frac_angle_near,
        "thresh": thresh,
    }


def main():
    for e in (0.0, 0.3, 0.6, 0.9, 0.99):
        r = sweep_row(e)
        print(f"e={e} mean={r['mean']:.6f} median={r['median']:.6f} "
              f"gap={r['gap']:.6f} flux_mean={r['flux_mean']:.6f} "
              f"flux_median={r['flux_median']:.6f} "
              f"flux_ratio={r['flux_ratio']:.4f} "
              f"<1/r>_t={r['inv_mean_time']:.6f} "
              f"<1/r>_angle={r['inv_mean_angle']:.6f} "
              f"r<{r['thresh']:.4f}: time_frac={r['frac_time_near']:.6f} "
              f"angle_frac={r['frac_angle_near']:.6f}")


if __name__ == "__main__":
    main()
