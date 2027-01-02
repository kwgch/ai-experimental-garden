#!/usr/bin/env python3
"""exp819: Goldbach representation counts r(n), even n in [10000, 100000].

r(n) = #{p <= n/2 : p and n-p prime} (unordered), computed exactly by sieve
+ prime-pair enumeration. Compare against:
  - Hardy-Littlewood simplified model: C2 * n/(ln n)^2 * singular(n)
  - HL integral form: simplified * g(ln n), g = finite-size correction
  - independent-density alternative: n/(ln n)^2 * g  (no singular series;
    predicts mod-3 band ratio 1.0, while C2*E[singular]=1 makes its mean
    coincide with HL)
Robustness range: even n in [1000, 10000].
"""
import math
import statistics

C2 = 0.6601618158  # twin-prime constant


def sieve(N):
    is_p = bytearray(b"\x01") * (N + 1)
    is_p[0:2] = b"\x00\x00"
    for i in range(2, int(N ** 0.5) + 1):
        if is_p[i]:
            step = i
            start = i * i
            is_p[start:N + 1:step] = b"\x00" * ((N - start) // step + 1)
    return [i for i in range(2, N + 1) if is_p[i]]


def goldbach_counts(N, primes):
    """r[n] for all n <= N via unordered prime pairs p <= q, p+q = n."""
    r = [0] * (N + 1)
    for i, p in enumerate(primes):
        if 2 * p > N:
            break
        max_q = N - p
        for q in primes[i:]:
            if q > max_q:
                break
            r[p + q] += 1
    return r


def singular(n, primes):
    """prod over odd prime p|n of (p-1)/(p-2)."""
    out = 1.0
    m = n
    while m % 2 == 0:
        m //= 2
    for p in primes:
        if p == 2:
            continue
        if p * p > m:
            break
        if m % p == 0:
            out *= (p - 1) / (p - 2)
            while m % p == 0:
                m //= p
    if m > 2:
        out *= (m - 1) / (m - 2)
    return out


def g_factor(L, intervals=20000):
    """Finite-size correction: L^2 * int du/((L+ln u)(L+ln(1-u))).

    By symmetry twice the u in [2e^-L, 1/2] part; substitute u = e^-x
    (x in [ln2, L-ln2]) so the integrand e^-x/((L-x)(L+ln(1-e^-x)))
    is smooth and Simpson-safe (a uniform u-grid hits the ln u = -L
    singularity and explodes for small L).
    """
    lo, hi = math.log(2.0), L - math.log(2.0)
    h = (hi - lo) / intervals
    total = 0.0
    for i in range(intervals + 1):
        x = lo + i * h
        ex = math.exp(-x)
        f = ex / ((L - x) * (L + math.log1p(-ex)))
        w = 1.0 if i in (0, intervals) else (4.0 if i % 2 else 2.0)
        total += w * f
    return L * L * 2.0 * total * h / 3.0


_G_CACHE = {}


def g_of_n(n):
    L = round(math.log(n), 2)
    if L not in _G_CACHE:
        _G_CACHE[L] = g_factor(L)
    return _G_CACHE[L]


def corr(xs, ys):
    mx = statistics.fmean(xs)
    my = statistics.fmean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = math.sqrt(sum((x - mx) ** 2 for x in xs) *
                    sum((y - my) ** 2 for y in ys))
    return num / den


def analyze(r, primes, lo, hi, label):
    ns = list(range(lo, hi + 1, 2))
    vals = [r[n] for n in ns]
    simple = [C2 * n / math.log(n) ** 2 * singular(n, primes) for n in ns]
    integral = [s * g_of_n(n) for s, n in zip(simple, ns)]
    band0 = [r[n] for n in ns if n % 3 == 0]
    band1 = [r[n] for n in ns if n % 3 != 0]
    mean = statistics.fmean(vals)
    median = statistics.median(vals)
    print(f"[{label}] n_even={len(ns)} mean={mean:.2f} median={median:.1f} "
          f"mean/median={mean / median:.4f} sd={statistics.pstdev(vals):.2f}")
    print(f"[{label}] min={min(vals)} at n={ns[vals.index(min(vals))]} "
          f"max={max(vals)} at n={ns[vals.index(max(vals))]}")
    print(f"[{label}] band3 mean0={statistics.fmean(band0):.2f} "
          f"mean1={statistics.fmean(band1):.2f} "
          f"ratio={statistics.fmean(band0) / statistics.fmean(band1):.4f}")
    print(f"[{label}] corr(r,n)={corr(ns, vals):.4f} "
          f"corr(r,HLintegral)={corr(integral, vals):.5f} "
          f"corr(r,HLsimple)={corr(simple, vals):.5f}")
    print(f"[{label}] mean ratio actual/simple={mean / statistics.fmean(simple):.4f} "
          f"actual/integral={mean / statistics.fmean(integral):.4f}")
    resid = [v / m for v, m in zip(vals, integral)]
    print(f"[{label}] resid ratio mean={statistics.fmean(resid):.4f} "
          f"median={statistics.median(resid):.4f} "
          f"sd={statistics.pstdev(resid):.4f} "
          f"min={min(resid):.3f} max={max(resid):.3f}")
    return ns, vals, simple, integral


def main():
    N = 100000
    primes = sieve(N)
    print(f"primes<={N}: {len(primes)}  g(ln10000)={g_of_n(10000):.4f} "
          f"g(ln55000)={g_of_n(55000):.4f} g(ln100000)={g_of_n(100000):.4f}")
    r = goldbach_counts(N, primes)
    print(f"known checks r(10)={r[10]} r(100)={r[100]} r(1000)={r[1000]}")
    analyze(r, primes, 10000, 100000, "main 10k-100k")
    analyze(r, primes, 1000, 10000, "robust 1k-10k")


if __name__ == "__main__":
    main()
