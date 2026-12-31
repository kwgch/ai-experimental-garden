"""exp625 transfer C x B: Granovetter threshold cascade.

Motif C (threshold/cliff, quantitative form from exp613 Eigen error
threshold) bet on a mean-field social cascade: thresholds theta ~ F,
adoption fraction iterates r_{t+1} = F(r_t).  Motif B: at the cliff
top with finite N, the mean final fraction is 0.5 but no society
ends near 0.5 (bimodal all-or-nothing).
Alternative mechanism: uniform[0,1] thresholds (F(r)=r, no
amplification).  Robustness: logistic thresholds.
"""
import math

import numpy as np

Phi = lambda x: 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def iterate(r0, cdf, steps=2000, tol=1e-13):
    r = r0
    for _ in range(steps):
        nxt = cdf(r)
        if abs(nxt - r) < tol:
            return nxt
        r = nxt
    return r


def normal_cdf(mu, sigma):
    return lambda r: Phi((r - mu) / sigma)


def logistic_cdf(mu, s):
    return lambda r: 1.0 / (1.0 + math.exp(-(r - mu) / s))


def tipping_point(mu, sigma, lo=0.0, hi=1.0):
    """Unstable fixed point of F(r)-r in (lo,hi) by bisection on the
    sign change from negative to positive; None if no such crossing."""
    f = lambda r: Phi((r - mu) / sigma) - r
    # scan for - to + crossing
    prev_r, prev_v = lo, f(lo)
    for i in range(1, 2001):
        r = lo + (hi - lo) * i / 2000
        v = f(r)
        if prev_v < 0 <= v:
            a, b = prev_r, r
            for _ in range(80):
                m = 0.5 * (a + b)
                if f(m) < 0:
                    a = m
                else:
                    b = m
            return 0.5 * (a + b)
        prev_r, prev_v = r, v
    return None


def agent_finals(n, reps, mu, sigma, r0, rng, steps=200):
    """Quenched thresholds; r_{t+1} = fraction(theta <= r_t).
    Vectorized over reps with sorted thresholds via searchsorted."""
    theta = np.sort(rng.normal(mu, sigma, size=(reps, n)), axis=1)
    r = np.full(reps, float(r0))
    for _ in range(steps):
        # count theta <= r per row
        idx = np.array([np.searchsorted(theta[i], r[i], side="right")
                        for i in range(reps)])
        nxt = idx / n
        if np.max(np.abs(nxt - r)) < 1e-12:
            r = nxt
            break
        r = nxt
    return r


def main():
    print("== deterministic normal thresholds mu=0.5 ==")
    for sigma in (0.1, 0.5):
        cdf = normal_cdf(0.5, sigma)
        deriv = 1.0 / (sigma * math.sqrt(2 * math.pi))
        print(f"sigma={sigma} F'(0.5)={deriv:.4f} " +
              " ".join(f"r0={r0}->{iterate(r0, cdf):.6f}"
                       for r0 in (0.01, 0.4, 0.49, 0.51, 0.99)))
    print("sigma_c =", 1.0 / math.sqrt(2 * math.pi))
    print("== alternative: uniform[0,1] thresholds ==")
    for r0 in (0.01, 0.4, 0.9):
        print(f"r0={r0} -> {iterate(r0, lambda r: min(max(r,0.0),1.0)):.6f}")
    print("== robustness: logistic thresholds mu=0.5 ==")
    for s in (0.1, 0.3):
        cdf = logistic_cdf(0.5, s)
        print(f"s={s} F'(0.5)={1/(4*s):.4f} " +
              " ".join(f"r0={r0}->{iterate(r0, cdf):.6f}"
                       for r0 in (0.01, 0.51, 0.99)))
    print("== mu=0.6 sigma=0.1 ==")
    print("tipping r* =", tipping_point(0.6, 0.1))
    cdf = normal_cdf(0.6, 0.1)
    for r0 in (0.5, 0.63, 0.64, 0.7):
        print(f"r0={r0} -> {iterate(r0, cdf):.6f}")
    print("== finite N agent, N=5000 reps=2000 ==")
    rng = np.random.default_rng(625)
    fin = agent_finals(5000, 2000, 0.5, 0.1, 0.5, rng)
    print(f"sigma0.1 r0=0.5: mean={fin.mean():.4f} median={np.median(fin):.4f} "
          f"P(>0.9)={np.mean(fin>0.9):.4f} P(<0.1)={np.mean(fin<0.1):.4f} "
          f"P(0.4-0.6)={np.mean((fin>0.4)&(fin<0.6)):.4f} sd={fin.std():.4f}")
    rng = np.random.default_rng(626)
    fin = agent_finals(5000, 2000, 0.5, 0.5, 0.01, rng)
    print(f"sigma0.5 r0=0.01: mean={fin.mean():.4f} median={np.median(fin):.4f} "
          f"sd={fin.std():.4f} theory_sd={math.sqrt(0.25/5000)/(1-2/math.sqrt(2*math.pi)):.4f}")


if __name__ == "__main__":
    main()
