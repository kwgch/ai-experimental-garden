"""exp439: root finding - bisection vs secant vs Newton under multiplicity,
noise, divergence, and float underflow (flat function)."""
import math, os, random, statistics
SCALE = float(os.environ.get("SCALE", "1"))

def bisect(f, a, b, tol=1e-12, maxn=200):
    fa = f(a); n = 1
    for _ in range(maxn):
        if b - a <= tol:
            break
        m = (a + b) / 2; fm = f(m); n += 1
        if fa * fm <= 0:
            b = m
        else:
            a, fa = m, fm
    return (a + b) / 2, n

def secant(f, x0, x1, tol=1e-12, maxn=200):
    f0, f1 = f(x0), f(x1); n = 2
    for _ in range(maxn):
        if abs(x1 - x0) <= tol:
            break
        x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
        x0, f0, x1 = x1, f1, x2; f1 = f(x1); n += 1
    return x1, n

def newton(f, df, x, tol=1e-12, maxn=200, mult=1):
    n = 0
    for _ in range(maxn):
        fx = f(x); n += 1
        if fx == 0:
            break
        step = mult * fx / df(x); x -= step
        if abs(step) <= tol:
            break
    return x, n

def safeguarded_newton(f, df, x, a, b, tol=1e-12, maxn=200):
    fa = f(a); n = 1
    for _ in range(maxn):
        fx = f(x); n += 1
        if fa * fx <= 0:
            b = x
        else:
            a, fa = x, fx
        if b - a <= tol:
            x = (a + b) / 2; break
        step = fx / df(x); xn = x - step
        if not (a < xn < b):
            xn = (a + b) / 2
        if abs(xn - x) <= tol:
            x = xn; break
        x = xn
    return x, n

def flat(x):
    d = x - 0.7
    return d * math.exp(-1.0 / (d * d)) if d != 0 else 0.0

def dflat(x):
    d = x - 0.7
    return math.exp(-1.0 / (d * d)) * (1 + 2.0 / (d * d)) if d != 0 else 0.0

def main():
    # Q1 simple root
    f = lambda x: x**3 - 2; df = lambda x: 3 * x * x
    print("Q1 x^3-2 tol1e-13 bisect", bisect(f, 1, 2, 1e-13),
          "secant", secant(f, 1, 2, 1e-13), "newton", newton(f, df, 1.3, 1e-13))
    # Q2/Q3 multiplicity
    for m, tol, maxn in [(7, 1e-12, 100), (3, 1e-10, 200)]:
        g = lambda x, m=m: (x - 0.7)**m * math.exp(x)
        dg = lambda x, m=m: math.exp(x) * (x - 0.7)**(m - 1) * (m + (x - 0.7))
        xb, nb = bisect(g, 0, 1.4, tol)
        xs, ns = secant(g, 0, 1.4, tol, maxn)
        xn, nn = newton(g, dg, 1.2, tol, maxn)
        xm, nm = newton(g, dg, 1.2, tol, maxn, mult=m)
        print(f"Q mult{m} tol{tol}: bisect n={nb} err={abs(xb-0.7):.3g} | "
              f"secant n={ns} err={abs(xs-0.7):.3g} | newton n={nn} err={abs(xn-0.7):.3g} | "
              f"modnewton n={nm} err={abs(xm-0.7):.3g}")
    # Q4 atan threshold
    def diverges(x0):
        x = x0
        for _ in range(50):
            x = x - (1 + x * x) * math.atan(x)
            if abs(x) > 10:
                return True
            if abs(x) < 1e-12:
                return False
        return abs(x) > 1
    lo, hi = 1.0, 1.5
    for _ in range(50):
        mid = (lo + hi) / 2
        if diverges(mid):
            hi = mid
        else:
            lo = mid
    fa = math.atan; dfa = lambda x: 1 / (1 + x * x)
    print(f"Q4 atan threshold={lo:.6f} newton1.38={newton(fa, dfa, 1.38, 1e-10)} "
          f"diverges1.42={diverges(1.42)}")
    x = 1.9
    for i in range(10):
        x = x - (1 + x * x) * math.atan(x)
    print("Q5 pure newton atan x0=1.9 after10 |x|=", abs(x),
          "safeguarded", safeguarded_newton(fa, dfa, 1.9, -2, 2, 1e-12))
    # Q6 noise: median vs mean (heavy tail check)
    reps = max(50, int(800 * SCALE)); sigma = 1e-5
    for name in ["bisect60", "secant20"]:
        errs = []
        for s in range(reps):
            rng = random.Random(7000 + s)
            nf = lambda x, rng=rng: (x - 0.7) + sigma * rng.gauss(0, 1)
            if name == "bisect60":
                a, b = 0.0, 1.4; fa_ = nf(a)
                for _ in range(60):
                    m = (a + b) / 2; fm = nf(m)
                    if fa_ * fm <= 0:
                        b = m
                    else:
                        a, fa_ = m, fm
                errs.append(abs((a + b) / 2 - 0.7))
            else:
                x0, x1 = 0.0, 1.4; f0, f1 = nf(x0), nf(x1)
                for _ in range(20):
                    if f1 == f0:
                        break
                    x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
                    x0, f0, x1 = x1, f1, x2; f1 = nf(x1)
                errs.append(abs(x1 - 0.7))
        errs.sort()
        print(f"Q6 noise sigma={sigma} {name} reps={reps} median={errs[reps//2]:.3g} "
              f"mean={statistics.mean(errs):.3g} p90={errs[int(reps*0.9)]:.3g}")
    # Q7 flat underflow
    # halfwidth where flat == 0.0 in float, scan outward from root
    hw = 0.0
    for i in range(1, 100000):
        d = i * 1e-6
        if flat(0.7 + d) == 0.0:
            hw = d
        else:
            break
    xb, nb = bisect(flat, 0, 1.4, 1e-12)
    xn, nn = newton(flat, dflat, 1.2, 1e-12, 100)
    xs, ns = secant(flat, 0, 1.4, 1e-12, 100)
    print(f"Q7 flat zero-halfwidth={hw:.4f} bisect x={xb:.6f} err={abs(xb-0.7):.4f} n={nb} | "
          f"newton100 x={xn:.6f} err={abs(xn-0.7):.4f} | secant x={xs:.6f} err={abs(xs-0.7):.3g} n={ns}")
    # Q8 derivative cost
    fc = lambda x: math.cos(x) - x; dfc = lambda x: -math.sin(x) - 1
    xs, ns = secant(fc, 0, 1, 1e-12)
    xn, nn = newton(fc, dfc, 0.5, 1e-12)
    print(f"Q8 cos-x tol1e-12 secant evals={ns} newton iters={nn} newton f+df evals={2*nn}")

if __name__ == "__main__":
    main()
