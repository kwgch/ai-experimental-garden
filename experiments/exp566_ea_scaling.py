#!/usr/bin/env python3
"""exp566 追試 (転移I系): c*(n) drift, flat-interval log width vs n,
E[T]min/(n ln n) approach to e. Exact DP only, fine c grid."""
import math

from exp565_ea_onemax import exact_mean, flat_interval


def main():
    cs = [0.7 + 0.05 * i for i in range(19)]  # 0.70 .. 1.60
    widths = {}
    for n in (100, 200, 400, 800):
        vals = []
        for c in cs:
            m, _ = exact_mean(n, c)
            vals.append(m)
        imin = min(range(len(cs)), key=lambda i: vals[i])
        # parabolic refine of c* on log c
        if 0 < imin < len(cs) - 1:
            x0, x1, x2 = (math.log(cs[imin - 1]), math.log(cs[imin]),
                          math.log(cs[imin + 1]))
            y0, y1, y2 = vals[imin - 1], vals[imin], vals[imin + 1]
            den = (x0 - x1) * (x0 - x2) * (x1 - x2)
            a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / den
            b = (x2 ** 2 * (y0 - y1) + x1 ** 2 * (y2 - y0)
                 + x0 ** 2 * (y1 - y2)) / den
            cstar = math.exp(-b / (2 * a)) if a > 0 else cs[imin]
        else:
            cstar = cs[imin]
        print(f"n={n}: grid c*={cs[imin]:.2f} refined c*={cstar:.4f} "
              f"E[T]min={vals[imin]:.1f} E[T]min/(n ln n)="
              f"{vals[imin]/(n*math.log(n)):.4f}", flush=True)
        for frac in (0.01, 0.05):
            lo, hi, cmid = flat_interval(cs, vals, frac)
            w_hi = math.log(hi / cstar)
            w_lo = math.log(cstar / lo)
            widths[(n, frac)] = math.log(hi / lo)
            print(f"  {frac:.0%} flat [{lo:.3f},{hi:.3f}] logwidth="
                  f"{math.log(hi/lo):.4f} hi/lo={w_hi/w_lo:.3f} "
                  f"(widths {w_hi:.3f}/{w_lo:.3f})", flush=True)
    print(f"5% logwidth ratio n800/n100="
          f"{widths[(800,0.05)]/widths[(100,0.05)]:.4f}")


if __name__ == "__main__":
    main()
