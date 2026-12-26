"""exp159: longest head run in n coin flips.

Poisson clumping: P(L<k) ~ exp(-n/2^(k+1)), so E[L] ~ log2 n - 1 +
gamma/ln2 = log2 n - 0.167 and sd ~ pi/(sqrt6 ln2) = 1.85 (does not
shrink with n; alternative: concentration with sd -> 0).
Exact CDF via recurrence a_n = a_{n-1} - (1-p) p^k a_{n-k-1} (n>k),
a_n = P(no k consecutive heads in n flips). Position count: n flips.
Summaries separated: mean / median / sd / tail probability.
Robustness: biased coin p=0.6 (same recurrence), either-symbol longest
run by simulation (clump rate doubles -> +1 shift).
"""
import math
import random
import sys


def prob_no_run(n, k, p=0.5):
    """P(no k consecutive heads in n flips with P(head)=p), exact."""
    if k > n:
        return 1.0
    q = 1.0 - p
    a = [1.0] * (n + 1)
    a[k] = 1.0 - p ** k
    for m in range(k + 1, n + 1):
        a[m] = a[m - 1] - q * p ** k * a[m - k - 1]
    return a[n]


def distribution(n, p=0.5):
    """PMF of longest head run L: P(L<=k)=prob_no_run(n,k+1)."""
    kmax = int(math.log(n) / math.log(1.0 / p)) + 30
    cdf = [prob_no_run(n, k + 1, p) for k in range(kmax + 1)]
    pmf = [cdf[0]] + [cdf[i] - cdf[i - 1] for i in range(1, len(cdf))]
    return pmf


def summarize(n, p=0.5):
    pmf = distribution(n, p)
    mean = sum(k * v for k, v in enumerate(pmf))
    var = sum((k - mean) ** 2 * v for k, v in enumerate(pmf))
    acc, median = 0.0, 0
    for k, v in enumerate(pmf):
        acc += v
        if acc >= 0.5:
            median = k
            break
    tail15 = sum(v for k, v in enumerate(pmf) if k >= 15)
    print(f"n={n} p={p}: mean={mean:.4f} median={median} sd={math.sqrt(var):.4f} "
          f"mean-log2n={mean - math.log2(n):.4f} P(L>=15)={tail15:.5f} "
          f"total={sum(pmf):.12f}", flush=True)
    return mean, median, math.sqrt(var), tail15


def either_symbol_mean(n, reps, seed):
    rng = random.Random(seed)
    tot = 0
    for _ in range(reps):
        best = cur = 1
        prev = rng.random() < 0.5
        for _ in range(n - 1):
            x = rng.random() < 0.5
            cur = cur + 1 if x == prev else 1
            prev = x
            if cur > best:
                best = cur
        tot += best
    return tot / reps


def main():
    if "--smoke" in sys.argv:
        # brute force check n=10, k=3
        cnt = 0
        for mask in range(1024):
            run = best = 0
            for i in range(10):
                run = run + 1 if (mask >> i) & 1 else 0
                best = max(best, run)
            if best < 3:
                cnt += 1
        print(f"smoke brute P(no 3-run, n=10)={cnt/1024:.6f} "
              f"recurrence={prob_no_run(10, 3):.6f}", flush=True)
        summarize(1024)
        return
    m1, med1, sd1, tail1 = summarize(1024)
    m2, _, sd2, _ = summarize(16384)
    m3, med3, sd3, _ = summarize(262144)
    print(f"increment n1024->262144: {m3-m1:.4f} (log2 ratio=8)", flush=True)
    summarize(1024, p=0.6)
    # periodic residual: n = 2^14 * sqrt(2) vs 2^14
    m_half, _, _, _ = summarize(23170)
    print(f"E(23170)-E(16384)={m_half-m2:.4f} (log2 sqrt2=0.5)", flush=True)
    e = either_symbol_mean(16384, 4000, 159001)
    print(f"either-symbol n=16384 reps=4000 mean={e:.4f} "
          f"diff vs heads-only={e-m2:.4f}", flush=True)
    e2 = either_symbol_mean(16384, 4000, 777159)
    print(f"either-symbol altseed mean={e2:.4f} diff={e2-m2:.4f}", flush=True)


if __name__ == "__main__":
    main()
