#!/usr/bin/env python3
"""exp581: Feigenbaum universality at finite period.

Superstable parameters R_n (critical point on a period-2^n cycle) for four
unimodal maps with quadratic maxima: logistic, sine, quadratic x^2+c, and a
shape-deformed logistic. D_n = (R_n-R_{n-1})/(R_{n+1}-R_n) should approach
delta = 4.669201609... for every map (universality), and geometric
extrapolation R_inf = R_6 + (R_6-R_5)/(delta-1) should land on the known
accumulation points. Roots of F(q) = f_q^{2^n}(x_c) - x_c are found by a
fine scan above R_{n-1} (first sign change) plus bisection. q is a
transformed parameter that increases along the cascade (q=-c for quadratic).
"""
import math
import statistics

DELTA = 4.669201609102990
R_INF = {"logistic": 3.569945672, "sine": 0.892486418}


def make_maps():
    return {
        # name: (f(q, x), x_c, initial scan (lo, hi) for period 1, first gap guess)
        "logistic": (lambda q, x: q * x * (1.0 - x), 0.5, (0.0, 4.0), 2.0),
        "sine": (lambda q, x: q * math.sin(math.pi * x), 0.5, (0.0, 1.0), 0.5),
        "quadratic": (lambda q, x: x * x - q, 0.0, (-1.0, 1.0), 1.2),
        "deformed": (
            lambda q, x: q * ((1.0 - (2 * x - 1) ** 2)
                               + 0.3 * (1.0 - (2 * x - 1) ** 2) ** 2) / 1.3,
            0.5, (0.0, 1.0), 0.5),
    }


def F(f, xc, q, period):
    x = xc
    for _ in range(period):
        x = f(q, x)
        if not math.isfinite(x) or abs(x) > 10.0:
            return math.copysign(1e6, x) if math.isfinite(x) else 1e6
    return x - xc


def first_root(f, xc, period, lo, hi, grid=20001):
    """First sign change of F on (lo, hi], refined by bisection."""
    # F(lo)=0 mathematically when lo is the previous superstable point
    # (its period divides this one); start a hair above lo so float
    # residual at lo cannot fake a sign change.
    lo = lo + (hi - lo) * 1e-7
    prev_q, prev_v = lo, F(f, xc, lo, period)
    for i in range(1, grid + 1):
        q = lo + (hi - lo) * i / grid
        v = F(f, xc, q, period)
        if v == 0.0:
            return q
        if prev_v != 0.0 and (v < 0) != (prev_v < 0):
            a, b, fa = prev_q, q, prev_v
            for _ in range(100):
                m = 0.5 * (a + b)
                fm = F(f, xc, m, period)
                if (fm < 0) == (fa < 0):
                    a, fa = m, fm
                else:
                    b = m
            return 0.5 * (a + b)
        prev_q, prev_v = q, v
    raise RuntimeError(f"no root period={period} in ({lo},{hi}]")


def superstable_sequence(f, xc, scan, first_gap, n_max=6):
    seq = [first_root(f, xc, 1, scan[0], scan[1])]
    gap = first_gap
    for n in range(1, n_max + 1):
        lo = seq[-1]
        r = first_root(f, xc, 2 ** n, lo, lo + gap)
        gap = r - lo
        seq.append(r)
    return seq


def deltas(seq):
    return [(seq[i] - seq[i - 1]) / (seq[i + 1] - seq[i])
            for i in range(1, len(seq) - 1)]


def main():
    results = {}
    for name, (f, xc, scan, gap) in make_maps().items():
        seq = superstable_sequence(f, xc, scan, gap)
        ds = deltas(seq)
        # period check: critical point returns after 2^n, not after 2^(n-1)
        checks = []
        for n, q in enumerate(seq):
            full = abs(F(f, xc, q, 2 ** n))
            half = abs(F(f, xc, q, 2 ** (n - 1))) if n >= 1 else None
            checks.append((full, half))
        extrap = seq[6] + (seq[6] - seq[5]) / (DELTA - 1.0)
        results[name] = (seq, ds, extrap)
        print(f"{name}: R={[round(v, 9) for v in seq]}")
        print(f"{name}: D1..D5={[round(v, 6) for v in ds]} "
              f"D5_err={ds[4] - DELTA:+.6f}")
        print(f"{name}: extrap_inf={extrap:.9f} "
              f"max|F_full|={max(c[0] for c in checks):.2e} "
              f"min|F_half|={min(c[1] for c in checks[1:]):.4f}")
        if name in R_INF:
            print(f"{name}: extrap_err_vs_known={extrap - R_INF[name]:+.3e}")
    dvals = [results["logistic"][1][4], results["sine"][1][4],
             results["quadratic"][1][4], results["deformed"][1][3]]
    print(f"D ensemble (deformed=D4, others D5): {[round(v,6) for v in dvals]}")
    print(f"mean={statistics.mean(dvals):.6f} median={statistics.median(dvals):.6f} "
          f"spread={max(dvals)-min(dvals):.6f}")
    print(f"|D5 sine-logistic|={abs(dvals[1]-dvals[0]):.6f}")
    errs = [abs(d - DELTA) for d in results["logistic"][1]]
    print(f"logistic |D_n-delta| n=1..5: {[f'{e:.6f}' for e in errs]}")


if __name__ == "__main__":
    main()
