"""exp164 (follow-up, Uncertainty164): Benford approach, phase vs modulus.

exp161: Uniform(0,1) products reach Benford by n=3 with a small
overshoot at n=5.  Question: is the overshoot sign / arrival time set
by |phi_1| alone or also by its phase?  Exact Fourier series:
P_d(n) = Benford_d + 2 Re sum_k c_{d,k} phi_k^n, where
phi_k = E[exp(2 pi i k log10 X)] and c_{d,k} is the Fourier coefficient
of the digit-d mantissa interval.  Multiplier families:
  A Uniform(0,1)      phi_k = ln10/(ln10+2 pi i k)
  C Uniform(1,10)     phi_k = same formula (predicted identical)
  B Uniform(0.5,1)    mantissa increment uniform on [log10 .5, 0]
  D lognormal s=0.5   phi_k = exp(-2 pi^2 k^2 s^2), real positive
  E lognormal s=0.25  same, slower
Alternative: support/width alone sets the approach, phase irrelevant.
Position count: mantissa circle [0,1).  Summaries: P1 and TV separated.
"""
import math
import sys

import numpy as np

KMAX = 4000
DIGITS = list(range(1, 10))


def digit_coeffs():
    # c[d][k] for k=1..KMAX: integral over [log10 d, log10(d+1)) of e^{-2pi i k x}
    k = np.arange(1, KMAX + 1)
    coeffs = {}
    for d in DIGITS:
        a, b = math.log10(d), math.log10(d + 1)
        coeffs[d] = (np.exp(-2j * np.pi * k * a)
                     - np.exp(-2j * np.pi * k * b)) / (2j * np.pi * k)
    return coeffs


def phi(family):
    k = np.arange(1, KMAX + 1, dtype=float)
    if family in ("A_unif01", "C_unif110"):
        return math.log(10) / (math.log(10) + 2j * np.pi * k)
    if family == "B_unif051":
        lo = math.log10(0.5)  # increment uniform on [lo, 0], width w=-lo
        w = -lo
        # E[e^{2pi i k Y}], Y~U[lo,0]: e^{pi i k lo} * sin(pi k w)/(pi k w)
        return np.exp(1j * np.pi * k * lo) * np.sin(np.pi * k * w) / (np.pi * k * w)
    if family.startswith("lognormal"):
        s = float(family.split("_")[1])
        return np.exp(-2 * np.pi ** 2 * k ** 2 * s ** 2).astype(complex)
    raise ValueError(family)


def digit_probs(family, n, coeffs):
    ph = phi(family) ** n
    out = {}
    for d in DIGITS:
        benford = math.log10(1 + 1 / d)
        out[d] = benford + 2 * np.real(np.sum(coeffs[d] * ph))
    return out


def tv(probs):
    return 0.5 * sum(abs(probs[d] - math.log10(1 + 1 / d)) for d in DIGITS)


def main():
    coeffs = digit_coeffs()
    families = ["A_unif01", "C_unif110", "B_unif051",
                "lognormal_0.5", "lognormal_0.25"]
    for fam in families:
        ph1 = phi(fam)[0]
        print(f"{fam}: |phi1|={abs(ph1):.4f} phase_deg={np.degrees(np.angle(ph1)):.1f}")
        arrival = None
        for n in range(1, 61):
            probs = digit_probs(fam, n, coeffs)
            t = tv(probs)
            if arrival is None and t < 0.01:
                arrival = n
            if n in (1, 2, 3, 4, 5, 7, 10, 13, 15, 20, 30, 40, 60):
                print(f"  n={n}: P1={probs[1]:.5f} TV={t:.5f} "
                      f"sum={sum(probs.values()):.6f}")
        print(f"  arrival TV<0.01 at n={arrival}")
    # A vs C identity check
    maxdiff = 0.0
    for n in range(1, 11):
        pa = digit_probs("A_unif01", n, coeffs)
        pc = digit_probs("C_unif110", n, coeffs)
        maxdiff = max(maxdiff, max(abs(pa[d] - pc[d]) for d in DIGITS))
    print(f"A_vs_C maxdiff n=1..10: {maxdiff:.3e}")
    # B overshoot scan
    p1s = [(n, digit_probs("B_unif051", n, coeffs)[1]) for n in range(1, 31)]
    nmax, vmax = max(p1s, key=lambda t: t[1])
    print(f"B P1 max over n=1..30: {vmax:.5f} at n={nmax}; "
          f"first n with P1>0.32: {[n for n, v in p1s if v > 0.32][:1]}")
    # E monotonicity / undershoot scan
    p1e = [digit_probs("lognormal_0.25", n, coeffs)[1] for n in range(1, 11)]
    print("E P1 n=1..10:", " ".join(f"{v:.5f}" for v in p1e))
    print(f"E monotone decreasing n=1..5: "
          f"{all(p1e[i] > p1e[i + 1] for i in range(4))}, "
          f"min n=1..10={min(p1e):.5f} benford={math.log10(2):.5f}")
    # Monte Carlo cross-check for B at n=13 and D at n=1
    rng = np.random.default_rng(4242)
    prod = np.prod(rng.uniform(0.5, 1.0, size=(200000, 13)), axis=1)
    mant = prod / 10 ** np.floor(np.log10(prod))
    print(f"MC B n=13 P1={np.mean(mant < 2):.5f} (exact above)")
    x = 10 ** rng.normal(0, 0.5, size=200000)
    mant = x / 10 ** np.floor(np.log10(x))
    print(f"MC D n=1 P1={np.mean(mant < 2):.5f}")


if __name__ == "__main__":
    main()
