#!/usr/bin/env python3
"""Experiment 301: RK4 (= Simpson for quadrature) order vs smoothness,
kink parity effect, and stiff-ODE stability limits (Euler / RK4).

Centre check: N, h, lambda stated per condition; errors are exact
(deterministic), slope = least-squares log-log fit. No sampling noise.
"""
import math
import os

SMOKE = os.environ.get("SMOKE") == "1"


def rk4_quad(f, a, b, n):
    """Integrate y'=f(t) with RK4, n steps (n even => Simpson panels)."""
    h = (b - a) / n
    y = 0.0
    for i in range(n):
        t = a + i * h
        k1 = f(t)
        k2 = f(t + h / 2)
        k3 = f(t + h / 2)
        k4 = f(t + h)
        y += h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return y


def midpoint_quad(f, a, b, n):
    h = (b - a) / n
    return h * sum(f(a + (i + 0.5) * h) for i in range(n))


def slope(ns, errs):
    xs = [math.log(1.0 / n) for n in ns]
    ys = [math.log(e) for e in errs]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den  # err ~ h^slope


def stiff(method, lam, h, T=1.0):
    """y' = lam*(y - cos t) - sin t, y(0)=1, exact y=cos t."""
    def f(t, y):
        return lam * (y - math.cos(t)) - math.sin(t)
    n = round(T / h)
    t, y = 0.0, 1.0
    for _ in range(n):
        if method == "euler":
            y += h * f(t, y)
        else:  # rk4
            k1 = f(t, y)
            k2 = f(t + h / 2, y + h * k1 / 2)
            k3 = f(t + h / 2, y + h * k2 / 2)
            k4 = f(t + h, y + h * k3)
            y += h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        t += h
        if abs(y) > 1e12:
            break
    return abs(y - math.cos(T))


def main():
    ns = [16, 32, 64, 128, 256] if not SMOKE else [16, 64]
    cases = [
        ("exp smooth", math.exp, 0.0, 1.0, math.e - 1),
        ("sqrt singular", math.sqrt, 0.0, 1.0, 2 / 3),
        ("sqrt [0,2] robustness", math.sqrt, 0.0, 2.0, 2 / 3 * 2 ** 1.5),
    ]
    for name, f, a, b, exact in cases:
        errs = [abs(rk4_quad(f, a, b, n) - exact) for n in ns]
        print(f"-- RK4 {name}: slope={slope(ns, errs):.4f}")
        for n, e in zip(ns, errs):
            print(f"   N={n} h={(b-a)/n:.5f} err={e:.6e}")
    errs = [abs(midpoint_quad(math.exp, 0.0, 1.0, n) - (math.e - 1)) for n in ns]
    print(f"-- midpoint exp: slope={slope(ns, errs):.4f} errs={[f'{e:.3e}' for e in errs]}")

    kink = lambda t: abs(t - 0.5)
    exact_kink = 0.25
    for label, kns in [("N=0 mod4", [16, 32, 64, 128, 256, 1024]),
                       ("N=2 mod4", [18, 34, 66, 130, 258, 102]),
                       ("N odd (kink mid-step)", [17, 33, 65, 129, 257, 1025])]:
        errs = [abs(rk4_quad(kink, 0.0, 1.0, n) - exact_kink) for n in kns]
        fit_ns = [n for n in kns if n != 102]
        fit_errs = [e for n, e in zip(kns, errs) if n != 102]
        s = slope(fit_ns, fit_errs) if all(e > 0 for e in fit_errs) else float("nan")
        print(f"-- RK4 kink {label}: slope={s:.4f}")
        for n, e in zip(kns, errs):
            print(f"   N={n} err={e:.6e} err*h^-2={e*n*n:.4f}")

    lam = -100.0
    for method, hs in [("euler", [0.04, 0.025, 0.02, 0.015, 0.01]),
                       ("rk4", [0.05, 0.04, 0.03, 0.025, 0.02, 0.01])]:
        for h in hs:
            print(f"-- stiff {method} lambda={lam} h={h} lambda*h={lam*h:.2f} "
                  f"final_err={stiff(method, lam, h):.6e}")


if __name__ == "__main__":
    main()
