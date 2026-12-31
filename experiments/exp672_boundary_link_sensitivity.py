"""exp672 follow-up: exponentially small boundary link sensitivity.

Interpolate open -> periodic with boundary link strength eps.
Critical eps_c (max|Im| = threshold) should scale like r^N with
r = sqrt(a/b): log10 eps_c has slope log10(r) per site. Mean, median
and fraction of |Im| are reported so a few outliers cannot fake it.
"""
import math

import numpy as np


def build(N, a, b, eps=0.0, reversed_link=False):
    M = np.zeros((N, N))
    for i in range(N - 1):
        M[i, i + 1] = a
        M[i + 1, i] = b
    if eps and N > 2:  # for N=2 corners coincide with off-diagonals
        if reversed_link:
            M[0, N - 1] = eps * a
            M[N - 1, 0] = eps * b
        else:
            M[0, N - 1] = eps * b
            M[N - 1, 0] = eps * a
    return M


def im_stats(N, a, b, eps, reversed_link=False):
    w = np.linalg.eigvals(build(N, a, b, eps, reversed_link))
    im = np.abs(w.imag)
    return {
        "max_im": float(im.max()),
        "mean_im": float(im.mean()),
        "median_im": float(np.median(im)),
        "frac_gt_01": float((im > 0.1).mean()),
    }


def eps_critical_log10(N, a, b, threshold):
    """Bisection on log10 eps for max|Im| = threshold."""
    lo, hi = -30.0, 0.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if im_stats(N, a, b, 10 ** mid)["max_im"] < threshold:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def slope(xs, ys):
    xs = np.array(xs, dtype=float)
    ys = np.array(ys, dtype=float)
    return float(((xs - xs.mean()) * (ys - ys.mean())).sum()
                 / ((xs - xs.mean()) ** 2).sum())


def main():
    for N in (20, 40):
        for loge in (-12, -10, -8, -6, -4, -2, 0):
            s = im_stats(N, 0.5, 1.5, 10.0 ** loge)
            print(f"N={N} eps=1e{loge} maxIm={s['max_im']:.4f} "
                  f"meanIm={s['mean_im']:.4f} medianIm={s['median_im']:.4f} "
                  f"frac>0.1={s['frac_gt_01']:.2f}", flush=True)
    Ns = [10, 15, 20, 25, 30, 40, 50]
    logs = []
    for N in Ns:
        lg = eps_critical_log10(N, 0.5, 1.5, 0.1)
        logs.append(lg)
        print(f"eps_c(maxIm0.1) N={N} log10={lg:.4f} perSite={lg / N:.4f}",
              flush=True)
    print(f"eps_c slope per site={slope(Ns, logs):.4f} "
          f"theory log10 r={math.log10(math.sqrt(0.5 / 1.5)):.4f}", flush=True)
    for N in (20, 40, 80):
        lg = eps_critical_log10(N, 0.9, 1.1, 0.05)
        print(f"WEAK eps_c(maxIm0.05) N={N} log10={lg:.4f} "
              f"perSite={lg / N:.4f} theorySlope="
              f"{math.log10(math.sqrt(0.9 / 1.1)):.4f}", flush=True)
    s = im_stats(40, 0.5, 1.5, 1.0, reversed_link=True)
    print(f"REVERSED link eps1 N40 maxIm={s['max_im']:.4f} "
          f"meanIm={s['mean_im']:.4f} medianIm={s['median_im']:.4f}",
          flush=True)
    s = im_stats(40, 0.5, 1.5, 1.0)
    print(f"CORRECT link eps1 N40 maxIm={s['max_im']:.4f} "
          f"meanIm={s['mean_im']:.4f} medianIm={s['median_im']:.4f}",
          flush=True)


if __name__ == "__main__":
    main()
