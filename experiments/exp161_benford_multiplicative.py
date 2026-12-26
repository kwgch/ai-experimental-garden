"""exp161: does a product of uniforms become Benford in a few steps?

X_n = U_1 ... U_n, U~Uniform(0,1). The value collapses to 0
(mean 2^-n, median ~exp(-(n-1/3))), but the mantissa is frac(log10 X_n),
a random walk on the circle. Its density has Fourier coefficients
phi(k)^n with phi(k)=E[U^(2*pi*i*k/ln10)] = 1/(1+2*pi*i*k/ln10),
|phi(1)| = 0.345, so deviations from uniform (Benford) decay like
0.345^n. Alternatives: (a) value collapse keeps digits biased;
(b) narrow multipliers Uniform(1,2) mix slowly (|phi(1)|~0.86);
(c) lattice increment sqrt(10) never mixes (|phi|=1);
(d) 10^Uniform(0,1) is exactly Benford after one step.
Position count: mantissa circle [0,1). Summaries separated: leading-digit
probabilities (interval integrals), TV distance to Benford, and
mean vs median of the value itself (heavy separation).
Exact Fourier series, no Monte Carlo noise.
"""
import cmath
import math
import sys

LN10 = math.log(10.0)


def phi(kind, k):
    t = 2.0 * math.pi * k / LN10
    if kind == "uniform01":
        return 1.0 / (1.0 + 1j * t)
    if kind == "uniform12":
        return (2.0 ** (1.0 + 1j * t) - 1.0) / (1.0 + 1j * t)
    if kind == "loguniform":
        return 0j if k != 0 else 1.0 + 0j
    raise ValueError(kind)


def leading_digit_probs(kind, n, kmax=4000):
    """P(leading digit = d) for product of n multipliers, exact series."""
    probs = []
    coeffs = [phi(kind, k) ** n for k in range(1, kmax + 1)]
    for d in range(1, 10):
        a, b = math.log10(d), math.log10(d + 1)
        s = 0j
        for k, c in enumerate(coeffs, start=1):
            s += c * (cmath.exp(-2j * math.pi * k * a)
                      - cmath.exp(-2j * math.pi * k * b)) / (2j * math.pi * k)
        probs.append((b - a) + 2.0 * s.real)
    return probs


def tv_to_benford(kind, n, kmax=600, grid=4001):
    """Total variation between mantissa density and uniform (=Benford)."""
    coeffs = [phi(kind, k) ** n for k in range(1, kmax + 1)]
    total = 0.0
    for j in range(grid):
        theta = j / (grid - 1)
        s = 0j
        for k, c in enumerate(coeffs, start=1):
            s += c * cmath.exp(-2j * math.pi * k * theta)
        f = 1.0 + 2.0 * s.real
        w = 0.5 if j in (0, grid - 1) else 1.0
        total += w * abs(f - 1.0)
    return 0.5 * total / (grid - 1)


def gamma_median(n):
    """Median of Gamma(shape=n, rate=1) via Poisson relation + bisection."""
    def cdf(x):
        term = math.exp(-x)
        s = term
        for j in range(1, n):
            term *= x / j
            s += term
        return 1.0 - s
    lo, hi = 0.0, float(n + 10)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if cdf(mid) < 0.5:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def sqrt10_cycle(steps=100):
    x, count1 = 1.0, 0
    for _ in range(steps):
        x *= math.sqrt(10.0)
        mantissa = x / 10.0 ** math.floor(math.log10(x))
        if int(mantissa) == 1:
            count1 += 1
    return count1 / steps


def main():
    if "--smoke" in sys.argv:
        p = leading_digit_probs("uniform01", 2, kmax=500)
        print(f"smoke n=2 P1={p[0]:.4f} sum={sum(p):.6f}", flush=True)
        return
    print(f"|phi1| uniform01={abs(phi('uniform01', 1)):.4f} "
          f"uniform12={abs(phi('uniform12', 1)):.4f}", flush=True)
    for n in (1, 2, 3, 5, 10):
        p = leading_digit_probs("uniform01", n)
        print(f"uniform01 n={n}: P1={p[0]:.6f} P9={p[8]:.6f} "
              f"sum={sum(p):.9f} min={min(p):.6f} max={max(p):.6f}",
              flush=True)
    for n in (2, 3, 5):
        print(f"uniform01 n={n}: TV_to_benford={tv_to_benford('uniform01', n):.6f}",
              flush=True)
    for n in (1, 5, 10, 20, 50):
        p = leading_digit_probs("uniform12", n)
        print(f"uniform12 n={n}: P1={p[0]:.6f} P9={p[8]:.6f}", flush=True)
    p = leading_digit_probs("loguniform", 1)
    print(f"loguniform n=1: P1={p[0]:.6f} P9={p[8]:.6f}", flush=True)
    print(f"sqrt10 cycle: P1_time_avg={sqrt10_cycle():.4f}", flush=True)
    for n in (5, 10, 20):
        mean = 0.5 ** n
        median = math.exp(-gamma_median(n))
        print(f"value n={n}: mean={mean:.6g} median={median:.6g} "
              f"mean/median={mean / median:.3f}", flush=True)
    print(f"benford P1={math.log10(2):.6f} P9={math.log10(10 / 9):.6f}",
          flush=True)


if __name__ == "__main__":
    main()
