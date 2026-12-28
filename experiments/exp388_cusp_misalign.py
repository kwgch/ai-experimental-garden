"""exp388: cusp misalignment breaks Simpson cancellation (Uncertainty387).
f_delta(x)=|sin((x-delta)/2)| on [0,2pi), integral=4, cusp at x=delta.
delta=alpha*h, h=2pi/n. Trapezoid & Simpson (n even) error / h^2 vs alpha.
Theory: trap coeff B2(alpha)/2, Simpson [2B2(alpha)-2B2(alpha/2)]/3, J=1.
Robustness: fixed delta=0.3 (alpha rotates with n).
"""
import math, os

SCALE = float(os.environ.get("SCALE", "1"))

def errors(n, delta):
    h = 2 * math.pi / n
    vals = [abs(math.sin((k * h - delta) / 2)) for k in range(n)]
    trap = h * sum(vals)
    simp = h / 3 * sum((4 if k % 2 == 1 else 2) * vals[k] for k in range(n))
    # Simpson weights on periodic grid: endpoints merge, w0=2? Standard composite
    # Simpson over [0,2pi] with n panels: w = 1,4,2,...,4,1 at x0..xn, xn=x0 periodic
    # so merged w0 = 2. Sum above uses exactly that.
    return trap - 4.0, simp - 4.0, h

def slope(ns, errs):
    xs = [math.log(n) for n in ns]; ys = [math.log(abs(e)) for e in errs]
    mx = sum(xs) / len(xs); my = sum(ys) / len(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)

def main():
    ns = [64, 128, 256, 512] if SCALE >= 0.5 else [64, 128]
    for alpha in [0.0, 0.2113248654, 0.25, 0.5, 0.7886751346, 1.0]:
        te, se = [], []
        for n in ns:
            h = 2 * math.pi / n
            t, s, _ = errors(n, alpha * h)
            te.append(t); se.append(s)
            print(f"alpha={alpha:.4f} n={n} trap_err={t:.6e} trap/h2={t/h**2:.5f} "
                  f"simp_err={s:.6e} simp/h2={s/h**2:.5f}", flush=True)
        print(f"alpha={alpha:.4f} trap_slope={slope(ns, te):.3f} simp_slope={slope(ns, se):.3f}", flush=True)
    for n in ns:
        h = 2 * math.pi / n
        t, s, _ = errors(n, 0.3)
        print(f"fixed_delta=0.3 n={n} alpha_eff={(0.3/h)%1:.4f} trap/h2={t/h**2:.5f} simp/h2={s/h**2:.5f}", flush=True)

if __name__ == "__main__":
    main()
