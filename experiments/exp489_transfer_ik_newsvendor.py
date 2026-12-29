"""exp489 transfer I x K: flatness of the newsvendor optimum under asymmetric loss.

Demand D, order q, cost C(q)=E[(q-D)+] + r*E[(D-q)+]  (co=1, cu=r).
Optimum q* is the r/(1+r) quantile.  Motif I (flat optimum) quantitative form:
halfwidth ~ sqrt(2*eps*C*/C'').  For normal demand C*=(r+1)*phi(z) and
C''=(r+1)*phi(z)/sigma, so the relative flat width is predicted invariant in r.
Motif K (asymmetry): the exact interval should tilt (upper side wider), and
other demand shapes should break the invariance in opposite directions.
"""
import bisect
import math
import random
from statistics import NormalDist

ND = NormalDist()
phi = lambda z: math.exp(-z * z / 2) / math.sqrt(2 * math.pi)


def cost_normal(q, r):
    return (phi(q) + q * ND.cdf(q)) + r * (phi(q) - q * (1 - ND.cdf(q)))


def cost_lognormal(q, r, s=1.0):
    if q <= 0:
        return 1e18
    mu = math.exp(s * s / 2)
    z = math.log(q) / s
    over = q * ND.cdf(z) - mu * ND.cdf(z - s)
    under = mu * (1 - ND.cdf(z - s)) - q * (1 - ND.cdf(z))
    return over + r * under


def cost_pareto(q, r, a=1.5):
    if q <= 0:
        return r * (a / (a - 1) - q)
    u = q ** (1 - a) / (a - 1)          # E[(D-q)+], xm=1
    return q - a / (a - 1) + (1 + r) * u


def cost_uniform(q, r):                  # D ~ U[0,2], mean 1
    if q <= 0:
        return r * (1 - q)
    if q >= 2:
        return q - 1
    return q * q / 4 + r * (2 - q) ** 2 / 4


def qstar(dist, r):
    p = r / (1 + r)
    if dist == "normal":
        return ND.inv_cdf(p)
    if dist == "lognormal":
        return math.exp(ND.inv_cdf(p))           # s=1, median 1
    if dist == "pareto":
        return (1 - p) ** (-1 / 1.5)
    if dist == "uniform":
        return 2 * p
    raise ValueError(dist)


COSTS = {"normal": cost_normal, "lognormal": cost_lognormal,
         "pareto": cost_pareto, "uniform": cost_uniform}
MEDIAN = {"normal": 0.0, "lognormal": 1.0, "pareto": 2 ** (1 / 1.5), "uniform": 1.0}


def width(cost, q, r, eps):
    target = cost(q, r) * (1 + eps)

    def find(sign):
        lo, hi = 0.0, 0.01
        while cost(q + sign * hi, r) < target and hi < 1e6:
            hi *= 2
        for _ in range(90):
            m = (lo + hi) / 2
            if cost(q + sign * m, r) < target:
                lo = m
            else:
                hi = m
        return (lo + hi) / 2

    return find(-1), find(1)


def empirical_width(r=9, n=400_000, seed=489):
    """Width measured from a finite demand sample (sorted + prefix sums)."""
    rng = random.Random(seed)
    xs = sorted(rng.gauss(0, 1) for _ in range(n))
    pref = [0.0]
    for x in xs:
        pref.append(pref[-1] + x)
    total = pref[-1]

    def ecost(q):
        i = bisect.bisect_left(xs, q)
        over = (q * i - pref[i]) / n
        under = ((total - pref[i]) - q * (n - i)) / n
        return over + r * under

    qhat = xs[min(n - 1, int(math.ceil(r / (1 + r) * n)) - 1)]
    target = ecost(qhat) * 1.01

    def find(sign):
        lo, hi = 0.0, 0.01
        while ecost(qhat + sign * hi) < target:
            hi *= 2
        for _ in range(60):
            m = (lo + hi) / 2
            if ecost(qhat + sign * m) < target:
                lo = m
            else:
                hi = m
        return (lo + hi) / 2

    return qhat, find(-1), find(1)


def main():
    for dist in ["normal", "lognormal", "pareto", "uniform"]:
        for r in [1, 3, 9, 19, 99]:
            q = qstar(dist, r)
            c = COSTS[dist]
            lo1, hi1 = width(c, q, r, 0.01)
            lo10, hi10 = width(c, q, r, 0.10)
            scale = 1.0 if dist == "normal" else q
            print(f"{dist:9s} r={r:2d} q*={q:8.4f} C*={c(q, r):8.4f} "
                  f"w1/scale={(lo1 + hi1) / scale:.4f} hi/lo1={hi1 / lo1:.3f} "
                  f"w10/scale={(lo10 + hi10) / scale:.4f} hi/lo10={hi10 / lo10:.3f} "
                  f"cost@median/C*={c(MEDIAN[dist], r) / c(q, r):.3f}")
    for seed in [489, 490, 491]:
        qhat, lo, hi = empirical_width(seed=seed)
        print(f"empirical normal r=9 seed={seed} qhat={qhat:.4f} "
              f"w1={lo + hi:.4f} lo={lo:.4f} hi={hi:.4f}")


if __name__ == "__main__":
    main()
