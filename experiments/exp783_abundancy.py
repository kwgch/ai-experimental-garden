"""exp783: abundancy sigma(n)/n distribution up to N=1e6 (exact linear sieve).

Mean is pinned by an exact identity to ~pi^2/6, but the median sits near the
factor 1.5 contributed by a single factor of 2, and the abundant fraction
(sigma(n)/n > 2) falls below the independent-exponent model because large
prime factors are absent at finite N. Odd n are almost never abundant.
Alternative mechanism: independent prime exponents (geometric), primes<=499
convolution gave P(>2)=0.244, median~1.52. Robustness: N=1e5 prefix.
"""
import math
import statistics as st


def sieve(N):
    """Linear sieve: sigma, omega (distinct prime factors), v2, squarefree."""
    sigma = [0] * (N + 1)
    omega = bytearray(N + 1)
    v2 = bytearray(N + 1)
    sqfree = bytearray(N + 1)
    exp_cnt = bytearray(N + 1)      # exponent of smallest prime factor
    p_pow = [0] * (N + 1)           # p**exp_cnt
    sigma_p = [0] * (N + 1)         # 1 + p + ... + p**exp_cnt
    primes = []
    is_comp = bytearray(N + 1)
    sigma[1] = 1
    sqfree[1] = 1
    p_pow[1] = 1
    sigma_p[1] = 1
    for i in range(2, N + 1):
        if not is_comp[i]:
            primes.append(i)
            exp_cnt[i] = 1
            p_pow[i] = i
            sigma_p[i] = 1 + i
            sigma[i] = 1 + i
            omega[i] = 1
            sqfree[i] = 1
            v2[i] = 1 if i == 2 else 0
        for p in primes:
            if i * p > N:
                break
            is_comp[i * p] = 1
            if i % p == 0:
                exp_cnt[i * p] = exp_cnt[i] + 1
                p_pow[i * p] = p_pow[i] * p
                sigma_p[i * p] = sigma_p[i] + p_pow[i * p]
                m = i // p_pow[i]
                sigma[i * p] = sigma_p[i * p] * (sigma[m] if m > 1 else 1)
                omega[i * p] = omega[i]
                sqfree[i * p] = 0
                v2[i * p] = v2[i] + (1 if p == 2 else 0)
                break
            else:
                exp_cnt[i * p] = 1
                p_pow[i * p] = p
                sigma_p[i * p] = 1 + p
                sigma[i * p] = sigma[i] * (1 + p)
                omega[i * p] = omega[i] + 1
                sqfree[i * p] = sqfree[i]
                v2[i * p] = v2[i] + (1 if p == 2 else 0)
    return sigma, omega, v2, sqfree


def summarize(sigma, lo, hi, label):
    vals = [sigma[n] / n for n in range(lo, hi + 1)]
    vals_sorted = sorted(vals)
    n = len(vals)
    mean = st.fmean(vals)
    median = st.median(vals)
    geo = math.exp(st.fmean(math.log(v) for v in vals))
    q90 = vals_sorted[int(0.90 * n)]
    q99 = vals_sorted[int(0.99 * n)]
    p15 = sum(1 for v in vals if v > 1.5) / n
    p2 = sum(1 for v in vals if v > 2.0) / n
    mx = max(range(lo, hi + 1), key=lambda k: sigma[k] / k)
    print(f"{label}: n={n} mean={mean:.5f} median={median:.5f} geomean={geo:.5f} "
          f"P>1.5={p15:.5f} P>2={p2:.5f} q90={q90:.4f} q99={q99:.4f} "
          f"max={sigma[mx]/mx:.4f} at n={mx}", flush=True)
    return dict(mean=mean, median=median, geo=geo, p15=p15, p2=p2,
                q90=q90, q99=q99, maxv=sigma[mx] / mx, argmax=mx)


def main():
    N = 1_000_000
    sigma, omega, v2, sqfree = sieve(N)
    # exact mean identity cross-check
    ident = sum((N // d) / d for d in range(1, N + 1)) / N
    print(f"mean identity (1/N)sum floor(N/d)/d = {ident:.6f} pi^2/6={math.pi**2/6:.6f}",
          flush=True)
    summarize(sigma, 1, N, "all N=1e6")
    summarize(sigma, 1, 100_000, "all N=1e5 (robustness prefix)")
    odd = [sigma[n] / n for n in range(1, N + 1, 2)]
    even = [sigma[n] / n for n in range(2, N + 1, 2)]
    for label, vals in (("odd", odd), ("even", even)):
        print(f"{label}: mean={st.fmean(vals):.5f} median={st.median(vals):.5f} "
              f"P>1.5={sum(1 for v in vals if v > 1.5)/len(vals):.5f} "
              f"P>2={sum(1 for v in vals if v > 2.0)/len(vals):.6f}", flush=True)
    perfect = [n for n in range(1, N + 1) if sigma[n] == 2 * n]
    print(f"perfect <=1e6: {perfect}", flush=True)


if __name__ == "__main__":
    main()
