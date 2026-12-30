#!/usr/bin/env python3
"""exp584: follow-up to exp583 (transfer I).

(1) The f_p asymmetry family f_p(x)=(p/x+x^p)/(p+1): half vs double
    penalty crossover. (2) Finite-n correction h_exact/h_AMISE and the
    half-ratio excess over AMISE as n grows. (3) Histogram origin shift
    for an asymmetric density Exp(1) (motif J boundary check).
"""
import math

from exp583_kde_bandwidth_transfer import golden_min, mise_kde


def f_p(p, x):
    return (p / x + x ** p) / (p + 1)


def h_amise(n):
    # R(K)=1/(2 sqrt(pi)), R(f'')=3/(8 sqrt(pi)) for N(0,1)
    return ((1 / (2 * math.sqrt(math.pi))) /
            (n * 3 / (8 * math.sqrt(math.pi)))) ** 0.2


def mise_hist_exp(w, n, origin=0.0):
    """Exact histogram MISE for Exp(1); int f^2 = 1/2."""
    sump2 = 0.0
    k0 = math.floor((0.0 - origin) / w) - 1
    k1 = math.ceil((40.0 - origin) / w)
    for k in range(k0, k1):
        a, b = origin + k * w, origin + (k + 1) * w
        fa = 1 - math.exp(-a) if a > 0 else 0.0
        fb = 1 - math.exp(-b) if b > 0 else 0.0
        p = fb - fa
        sump2 += p * p
    return (1 - sump2) / (n * w) - sump2 / w + 0.5


def main():
    print("f_p asymmetry: p half double double/half")
    for p in (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0):
        fh, fd = f_p(p, 0.5), f_p(p, 2.0)
        print(f"  p={p}: half={fh:.4f} double={fd:.4f} ratio={fd/fh:.4f}")
    # crossover root of f_p(2)-f_p(0.5)=0 in (0.1, 3) besides p=0
    g = lambda p: f_p(p, 2.0) - f_p(p, 0.5)
    lo, hi = 0.1, 3.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if g(lo) * g(mid) <= 0:
            hi = mid
        else:
            lo = mid
    print(f"  crossover p*={(lo+hi)/2:.6f}")
    print("finite-n: n h_exact h_amise ratio half_ratio excess_over_1.6125")
    xs, ys = [], []
    prev_excess = None
    monotone = True
    for n in (50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000):
        h, m = golden_min(lambda h: mise_kde(h, n))
        ha = h_amise(n)
        half = mise_kde(h / 2, n) / m
        excess = half - 1.6125
        if prev_excess is not None and excess > prev_excess:
            monotone = False
        prev_excess = excess
        xs.append(math.log(n))
        ys.append(math.log(h / ha - 1))
        print(f"  n={n}: h={h:.4f} h_amise={ha:.4f} ratio={h/ha:.4f} "
              f"half={half:.4f} excess={excess:.4f}")
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    slope = (sum((x - mx) * (y - my) for x, y in zip(xs, ys)) /
              sum((x - mx) ** 2 for x in xs))
    print(f"  log-log slope of (ratio-1) = {slope:.4f}; excess monotone decreasing: {monotone}")
    n = 2000
    w0, m0 = golden_min(lambda w: mise_hist_exp(w, n, 0.0), 0.02, 3.0)
    w1, m1 = golden_min(lambda w: mise_hist_exp(w, n, w / 2), 0.02, 3.0)
    print(f"EXP hist n={n}: origin0 w*={w0:.4f} MISE={m0:.6f}; "
          f"origin=w/2 w*={w1:.4f} MISE={m1:.6f} ratio={m1/m0:.4f}")
    for frac in (0.0, 0.25, 0.5, 0.75):
        print(f"  origin={frac}*w0 at fixed w0: MISE ratio="
              f"{mise_hist_exp(w0, n, frac*w0)/m0:.4f}")


if __name__ == "__main__":
    main()
