"""exp315: polynomial interpolation -- equispaced vs Chebyshev nodes.
Runge f=1/(1+25x^2) (poles +-i/5), entire exp(x), nonsmooth |x|,
far-pole 1/(1+4x^2). Barycentric interpolation, dense grid max error,
Lebesgue constant, nodal polynomial omega max."""
import math, os

SCALE = float(os.environ.get("SCALE", "1"))

def equi_nodes(n):
    return [-1.0 + 2.0 * j / n for j in range(n + 1)]

def cheb_nodes(n):
    # Chebyshev roots of T_{n+1}, sorted ascending
    return sorted(math.cos((2 * j + 1) * math.pi / (2 * (n + 1))) for j in range(n + 1))

def bary_weights(xs):
    w = []
    for j, xj in enumerate(xs):
        p = 1.0
        for k, xk in enumerate(xs):
            if k != j:
                p *= (xj - xk)
        w.append(1.0 / p)
    return w

def interp(xs, w, ys, x):
    for xj, yj in zip(xs, ys):
        if abs(x - xj) < 1e-14:
            return yj
    num = den = 0.0
    for xj, wj, yj in zip(xs, w, ys):
        t = wj / (x - xj)
        num += t * yj; den += t
    return num / den

def lebesgue(xs, w, grid):
    best = 0.0
    for x in grid:
        if any(abs(x - xj) < 1e-14 for xj in xs):
            continue
        terms = [abs(wj / (x - xj)) for xj, wj in zip(xs, w)]
        best = max(best, sum(terms) / abs(sum(wj / (x - xj) for xj, wj in zip(xs, w))))
    return best

def omega_max(xs, grid):
    return max(abs(math.prod(x - xj for xj in xs)) for x in grid)

FUNCS = {
    "runge25": lambda x: 1.0 / (1.0 + 25.0 * x * x),
    "runge4": lambda x: 1.0 / (1.0 + 4.0 * x * x),
    "exp": math.exp,
    "abs": abs,
}

def main():
    m = max(2001, int(20001 * SCALE))
    grid = [-1.0 + 2.0 * i / (m - 1) for i in range(m)]
    center = [x for x in grid if abs(x) <= 0.5]
    for n in (4, 8, 16, 32):
        for kind, nodes in (("equi", equi_nodes(n)), ("cheb", cheb_nodes(n))):
            w = bary_weights(nodes)
            leb = lebesgue(nodes, w, grid)
            om = omega_max(nodes, grid)
            print(f"n={n} {kind} lebesgue {leb:.6g} omega_max {om:.6g}")
            for fname, f in FUNCS.items():
                ys = [f(x) for x in nodes]
                err = max(abs(interp(nodes, w, ys, x) - f(x)) for x in grid)
                err_c = max(abs(interp(nodes, w, ys, x) - f(x)) for x in center)
                # edge region
                err_e = max(abs(interp(nodes, w, ys, x) - f(x)) for x in grid if abs(x) > 0.8)
                print(f"n={n} {kind} {fname} maxerr {err:.6g} center_err {err_c:.6g} edge_err {err_e:.6g}")
    # ratios headline
    print("rho bernstein", 0.2 + math.sqrt(1.04), "rho^-16", (0.2 + math.sqrt(1.04)) ** -16,
          "rho^-32", (0.2 + math.sqrt(1.04)) ** -32)

if __name__ == "__main__":
    main()
