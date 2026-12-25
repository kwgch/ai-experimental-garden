"""Exp087 (follow-up, Uncertainty 91): expected isolated-pair count in
torus RGG at mu = log n, by exact integral instead of simulation.

E[#pairs] = C(n,2) * int_{|u|<=r} (1 - A_union(|u|))^(n-2) du,
A_union(d) = 2 pi r^2 - overlap(d), pi r^2 n = mu.
With t = d/r and overlap = r^2 f(t):
E = (n-1) mu * int_0^1 t (1 - r^2 (2 pi - f(t)))^(n-2) dt.
Laplace: pairs ~ (pi^2/4)/mu, i.e. 1/log n decay, not mu/sqrt(n).
"""
import math, sys

def f_overlap(t):
    """Overlap area of two unit disks at centre distance t (0<=t<=2)."""
    return 2.0 * math.acos(min(1.0, t / 2.0)) - 0.5 * t * math.sqrt(max(0.0, 4.0 - t * t))

def expected_pairs(n, mu=None, poisson=False, intervals=20000):
    if mu is None:
        mu = math.log(n)
    r2 = mu / (math.pi * n)
    def integrand(t):
        a = r2 * (2.0 * math.pi - f_overlap(t))  # union area
        if poisson:
            return t * math.exp(-n * a)
        return t * math.exp((n - 2.0) * math.log1p(-a))
    # Simpson on [0,1]; integrand peaks at t ~ 1/mu, width ~ 1/mu.
    h = 1.0 / intervals
    total = integrand(0.0) + integrand(1.0)
    for i in range(1, intervals):
        total += (4.0 if i % 2 else 2.0) * integrand(i * h)
    return (n - 1.0) * mu * total * h / 3.0

if __name__ == "__main__":
    for n in (600, 2400, 9600, 10**6):
        mu = math.log(n)
        p = expected_pairs(n)
        print(f"n={n} mu={mu:.4f} pairs={p:.5f} pairs*mu={p * mu:.4f} "
              f"asymp={math.pi**2 / 4 / mu:.5f} exp(-1-pairs)={math.exp(-1 - p):.4f}")
    n = math.exp(20.0)
    p = expected_pairs(n, mu=20.0)
    print(f"mu=20 pairs={p:.5f} pairs*mu={p * 20:.4f} asymp={math.pi**2 / 80:.5f}")
    exact = expected_pairs(9600)
    pois = expected_pairs(9600, poisson=True)
    coarse = expected_pairs(9600, intervals=5000)
    print(f"n=9600 poisson={pois:.5f} exact/poisson={exact / pois:.5f} "
          f"refinement_diff={abs(exact - coarse):.2e}")
