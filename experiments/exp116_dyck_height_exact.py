#!/usr/bin/env python3
"""Exact height distribution of uniform Dyck paths via the reflection
series for a strip [0, h]:

  #{Dyck semilength n, max height <= h}
    = sum_k [ C(2n, n + k(h+2)) - C(2n, n-1 + k(h+2)) ]

(k = 0 term alone is Catalan(n) - ... ; for h >= n only k=0 survives and
gives Catalan(n).) Probabilities use log-binomials; E[max] = sum_h P(max>h).
Follow-up to exp113 / Uncertainty 118: does E[max]/sqrt(n) -> sqrt(pi),
and how fast?
"""
import math


def log_binom(nn, kk):
    if kk < 0 or kk > nn:
        return float("-inf")
    return (math.lgamma(nn + 1) - math.lgamma(kk + 1)
            - math.lgamma(nn - kk + 1))


def log_catalan(n):
    return log_binom(2 * n, n) - math.log(n + 1)


def cdf_max(n, h):
    """P(max height <= h) for uniform Dyck path of semilength n."""
    if h < 1:
        return 0.0
    if h >= n:
        return 1.0
    period = h + 2
    lc = log_catalan(n)
    total = 0.0
    k = 0
    while True:
        added = False
        for kk in ((0,) if k == 0 else (k, -k)):
            for sign, base in ((1, n), (-1, n - 1)):
                lb = log_binom(2 * n, base + kk * period)
                if lb != float("-inf"):
                    total += sign * math.exp(lb - lc)
                    added = True
        if not added and k > 0:
            break
        k += 1
    return total


def height_stats(n):
    # E[max] = sum_{h>=0} P(max > h); truncate where tail < 1e-9
    # (reflection-series cancellation floors the CDF near 1-1e-10).
    h = 0
    expect = 0.0
    median = None
    p_le_sqrt = cdf_max(n, int(math.floor(math.sqrt(n))))
    while True:
        c = cdf_max(n, h)
        expect += 1.0 - c
        if median is None and c >= 0.5:
            median = h
        if 1.0 - c < 1e-9 or h >= n:
            break
        h += 1
    return {"n": n, "mean": expect, "coeff": expect / math.sqrt(n),
            "median": median, "median_coeff": median / math.sqrt(n),
            "p_le_sqrt": p_le_sqrt, "h_max_used": h}


def main():
    rows = []
    for n in (100, 400, 1600, 6400, 25600):
        r = height_stats(n)
        rows.append(r)
        print(f"n={n} E[max]={r['mean']:.6f} coeff={r['coeff']:.6f} "
              f"sqrt(pi)-coeff={math.sqrt(math.pi) - r['coeff']:.6f} "
              f"median={r['median']} median_coeff={r['median_coeff']:.4f} "
              f"P(max<=sqrt(n))={r['p_le_sqrt']:.6f} h_used={r['h_max_used']}")
    # log-log slope of the deficit vs n (least squares)
    xs = [math.log(r["n"]) for r in rows]
    ys = [math.log(math.sqrt(math.pi) - r["coeff"]) for r in rows]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    slope = (sum((x - mx) * (y - my) for x, y in zip(xs, ys))
             / sum((x - mx) ** 2 for x in xs))
    print(f"deficit log-log slope={slope:.4f}")
    print("deficit*sqrt(n): " + " ".join(
        f"{(math.sqrt(math.pi) - r['coeff']) * math.sqrt(r['n']):.4f}"
        for r in rows))
    print("deficit*n^0.4: " + " ".join(
        f"{(math.sqrt(math.pi) - r['coeff']) * r['n'] ** 0.4:.4f}"
        for r in rows))
    coeffs = [r["coeff"] for r in rows]
    print("coeff monotone increasing:",
          all(b > a for a, b in zip(coeffs, coeffs[1:])))


if __name__ == "__main__":
    main()
