#!/usr/bin/env python3
"""exp385: trapezoid vs Simpson, periodic vs nonperiodic vs cusp vs singular.

Deterministic quadrature; reference values exact/series. Noise = roundoff only.
"""
import math
import os


def bessel_i0(x=1.0):
    s, m = 0.0, 0
    while True:
        t = (x / 2) ** (2 * m) / (math.factorial(m) ** 2)
        s += t
        m += 1
        if t < 1e-20:
            return s


def trap(f, a, b, n):
    h = (b - a) / n
    return h * (0.5 * f(a) + sum(f(a + i * h) for i in range(1, n)) + 0.5 * f(b))


def simp(f, a, b, n):
    assert n % 2 == 0
    h = (b - a) / n
    s = f(a) + f(b)
    s += 4 * sum(f(a + i * h) for i in range(1, n, 2))
    s += 2 * sum(f(a + i * h) for i in range(2, n, 2))
    return s * h / 3


CASES = [
    ("periodic exp(cos x)", lambda x: math.exp(math.cos(x)), 0.0, 2 * math.pi,
     2 * math.pi * bessel_i0(1.0)),
    ("nonperiodic exp(x)", math.exp, 0.0, 1.0, math.e - 1),
    ("cusp |sin(x/2)|", lambda x: abs(math.sin(x / 2)), 0.0, 2 * math.pi, 4.0),
    ("singular sqrt(x)", math.sqrt, 0.0, 1.0, 2 / 3),
    # robustness: shifted full-period interval (still periodic)
    ("shifted periodic exp(cos x)", lambda x: math.exp(math.cos(x)), 0.3,
     0.3 + 2 * math.pi, 2 * math.pi * bessel_i0(1.0)),
]


def errors(case, ns):
    name, f, a, b, ref = case
    rows = {}
    print(f"[{name}] ref={ref:.15f}")
    for n in ns:
        et = abs(trap(f, a, b, n) - ref)
        es = abs(simp(f, a, b, n) - ref)
        rows[n] = (et, es)
        print(f"  n={n}: trap_err={et:.4e} simp_err={es:.4e} "
              f"simp/trap={es / et if et else float('nan'):.4e}")
    if 64 in rows and 256 in rows:
        for idx, label in [(0, "trap"), (1, "simp")]:
            if rows[64][idx] > 0 and rows[256][idx] > 0:
                slope = math.log(rows[256][idx] / rows[64][idx]) / math.log(4)
                print(f"  slope64-256 {label}={slope:.4f}")
            else:
                print(f"  slope64-256 {label}=roundoff-floor")
    return rows


def main():
    scale = float(os.environ.get("SCALE", "1"))
    ns = [4, 8, 16, 32, 64, 256] if scale >= 1 else [4, 8, 16, 64]
    for case in CASES:
        errors(case, ns)


if __name__ == "__main__":
    main()
