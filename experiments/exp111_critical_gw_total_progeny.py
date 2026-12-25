#!/usr/bin/env python3
"""Critical Galton-Watson total progeny tails, exact pmf recurrences.

Kemperman: P(T=n) = (1/n) P(S_n = -1), S_n = sum of (X_i - 1).
- Poisson(1): Borel, p1=e^-1, p_{n+1}/p_n = e^-1 (1+1/n)^(n-1)
- Geometric mean1 var2 (P(X=k)=2^-(k+1)): p1=1/2, ratio=(2n-1)/(2(n+1))
- Binary {0,2}: odd n only, p_n = C(n,(n-1)/2) 2^-n / n (lgamma)
Survival sums to N plus a tail integral using the measured
c_eff = p_N N^(3/2) (form n^-3/2 assumed only beyond N=400000).
"""
import math

N = 400000
THRESHOLDS = (1000, 10000)


def poisson_pmf(n):
    return math.exp((n - 1) * math.log(n) - n - math.lgamma(n + 1)) if n > 1 else math.exp(-1)


def geometric_pmf(n):
    # (1/n) C(2n-2, n-1) 2^-(2n-1)
    return math.exp(-math.log(n) + math.lgamma(2 * n - 1) - 2 * math.lgamma(n)
                    - (2 * n - 1) * math.log(2))


def binary_pmf(n):
    if n % 2 == 0:
        return 0.0
    m = (n - 1) // 2
    return math.exp(-math.log(n) + math.lgamma(n + 1) - math.lgamma(m + 1)
                    - math.lgamma(n - m + 1) - n * math.log(2))


def survival(kind, n_max=N):
    """Return dict threshold->P(T>thr), plus diagnostics."""
    if kind == "poisson":
        p, step = math.exp(-1), 1
        ratio = lambda n: math.exp(-1) * (1 + 1 / n) ** (n - 1)
    elif kind == "geometric":
        p, step = 0.5, 1
        ratio = lambda n: (2 * n - 1) / (2 * (n + 1))
    elif kind == "binary":
        p, step = 0.5, 2
        ratio = None
    else:
        raise ValueError(kind)
    cum = {}          # P(T <= thr)
    total = 0.0
    trunc_mean_part = 0.0   # sum_{n<=10000} n p_n
    cdf_at = {}
    n = 1
    last_p, last_n = p, 1
    while n <= n_max:
        if kind == "binary":
            p = binary_pmf(n)
        total += p
        if n <= 10000:
            trunc_mean_part += n * p
        for thr in THRESHOLDS:
            if n == thr or (kind == "binary" and n == thr + 1):
                cdf_at[thr] = total - (p if n > thr else 0.0)
        last_p, last_n = p, n
        if ratio is not None and n < n_max:
            p = p * ratio(n)
        n += step
    c_eff = last_p * last_n ** 1.5
    # tail beyond n_max: integral of c x^-3/2 (halved density for binary parity)
    tail = c_eff / math.sqrt(last_n) if kind == "binary" else 2 * c_eff / math.sqrt(last_n)
    out = {thr: 1.0 - cdf_at[thr] for thr in THRESHOLDS}
    # 1-cdf already includes tail implicitly; cross-check with explicit sum+tail
    explicit = (1.0 - total)  # = tail beyond n_max by normalization
    return out, {"c_eff": c_eff, "tail_beyond_N": explicit,
                 "tail_integral_est": tail, "total_to_N": total,
                 "trunc_mean_part": trunc_mean_part}


def main():
    res = {}
    for kind in ("poisson", "geometric", "binary"):
        out, diag = survival(kind)
        res[kind] = out
        print(kind, {k: round(v, 8) for k, v in out.items()},
              "c_eff=%.6f tailN=%.8f tailInt=%.8f" % (diag["c_eff"], diag["tail_beyond_N"], diag["tail_integral_est"]))
        if kind == "poisson":
            print("poisson E[min(T,10000)]=%.4f" % (diag["trunc_mean_part"] + 10000 * out[10000]))
            print("poisson ratio P>1000/P>10000=%.5f" % (out[1000] / out[10000]))
            print("poisson P(T=1)=%.6f P(T=2)=%.6f cum2=%.6f" %
                  (poisson_pmf(1), poisson_pmf(2), poisson_pmf(1) + poisson_pmf(2)))
    print("geometric/poisson P>10000=%.5f" % (res["geometric"][10000] / res["poisson"][10000]))
    print("binary/poisson P>10000=%.5f" % (res["binary"][10000] / res["poisson"][10000]))
    print("theory sqrt(2/(pi*10000))=%.8f 1/sqrt2=%.5f sqrt10=%.5f" %
          (math.sqrt(2 / (math.pi * 10000)), 1 / math.sqrt(2), math.sqrt(10)))


if __name__ == "__main__":
    main()
