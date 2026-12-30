#!/usr/bin/env python3
"""exp598: phase boundary of long-branch attraction (follow-up to exp597).

diff(p,q,r) = P_wrong - P_true = (1/4)[c(a^2+b^2) - 2ab].  Locate the
thresholds p* (q=r=0.05) and r* (p=0.30,q=0.05) by bisection on exact
enumeration, compute L95 = (1.645 * sd_site / diff)^2 for p=0.25 and 0.35,
and validate by simulation inside the boundary (p=0.20), at the two L95
design points, and for NJ degradation at p=0.35.  Predictions 4059-4065.
"""
import math
import sys

sys.path.insert(0, "/home/hatch/workspace/experimental-garden/experiments")
from exp597_felsenstein import closed_form, exact_patterns, informative, simulate, show


def diff_exact(p, q, r):
    pt, pw, _ = informative(exact_patterns(p, q, r))
    return pw - pt


def bisect(f, lo, hi, tol=1e-10):
    flo = f(lo)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if (f(mid) > 0) == (flo > 0):
            lo, flo = mid, f(mid)
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


def l95(p, q=0.05, r=0.05):
    pt, pw, _ = closed_form(p, q, r)
    diff = pw - pt
    sd = math.sqrt(pt + pw - diff * diff)
    return (1.644854 * sd / diff) ** 2, diff, sd


def main():
    smoke = "--smoke" in sys.argv
    scale = 10 if smoke else 1
    p_star = bisect(lambda p: diff_exact(p, 0.05, 0.05), 0.05, 0.45)
    r_star = bisect(lambda r: diff_exact(0.30, 0.05, r), 0.01, 0.45)
    print(f"p_star={p_star:.6f} r_star={r_star:.6f}")
    for p in (0.20, 0.25, 0.30, 0.35):
        pt, pw, p3 = closed_form(p, 0.05, 0.05)
        val, diff, sd = l95(p) if pw > pt else (float("nan"), pw - pt, math.sqrt(pt + pw - (pw - pt) ** 2))
        print(f"p={p}: Pt={pt:.6f} Pw={pw:.6f} diff={diff:.6f} sd_site={sd:.4f} L95={val:.1f}")
    l25, _, _ = l95(0.25)
    l35, _, _ = l95(0.35)
    print(f"L95 ratio p0.25/p0.35 = {l25/l35:.3f} (L95 values {l25:.1f} / {l35:.1f})")
    show("inside boundary p0.20", simulate(0.20, 0.05, 0.05, 1000, 1000 // scale, 59801))
    show("L95 design p0.25 L1452", simulate(0.25, 0.05, 0.05, 1452, 800 // scale, 59802))
    show("L95 design p0.35 L85", simulate(0.35, 0.05, 0.05, 85, 4000 // scale, 59803))
    show("NJ degradation p0.35", simulate(0.35, 0.05, 0.05, 400, 2000 // scale, 59804))


if __name__ == "__main__":
    main()
