"""exp142 (Uncertainty143): exact BST height distribution to n=2,000,000.

Recurrence F_n(h) = P(height<=h) = (1/n) * sum_k F_k(h-1) F_{n-1-k}(h-1),
i.e. (1/n) times the convolution of F(h-1) with itself at index n-1.
FFT convolution per h gives exact (up to float error) CDFs for all n at
once, extending exp139's simulation (n<=200000) by 10x.
Centre: 4.311 ln n - 1.953 ln ln n minus a finite-n correction ~4.3
(exp139); alternative: correction drifts with ln ln n, or no correction.
Positions = n nodes; summaries: mean / median / sd of height, ratio to
mean depth 2H_n-4. Robustness/validation: n=20000 exact mean vs exp139
simulation 34.015 (SE 0.100); small-n brute force in tests.
"""
import math
import sys
import time

import numpy as np

TARGETS = [10000, 20000, 100000, 200000, 1000000, 2000000]


def exact_cdfs(n_max, targets):
    """Return {n: [F_n(h) for h=0..]} until survival at max target < 1e-13."""
    size = 1
    while size < 2 * (n_max + 1):
        size *= 2
    F = np.zeros(n_max + 1)
    F[0] = 1.0
    cdfs = {n: [1.0 if n == 0 else 0.0] for n in targets}
    inv = 1.0 / np.arange(1, n_max + 1)
    h = 0
    while True:
        h += 1
        conv = np.fft.irfft(np.fft.rfft(F, size) ** 2, size)[:n_max]
        Fn = np.empty(n_max + 1)
        Fn[0] = 1.0
        Fn[1:] = conv * inv
        F = np.clip(Fn, 0.0, 1.0)
        for n in targets:
            cdfs[n].append(float(F[n]))
        # FFT float error plateaus survival around 1e-10; 1e-9 is enough
        # (mean contribution of the remaining tail < 1e-7).
        if (1.0 - F[max(targets)] < 1e-9 and h > 10) or h >= 140:
            break
    return cdfs


def summarize(n, cdf):
    # cdf[h] = P(H<=h); mean = sum_{h>=0} P(H>h); E[H^2] = sum (2h+1)P(H>h)
    mean = sum(1.0 - c for c in cdf)
    e2 = sum((2 * h + 1) * (1.0 - c) for h, c in enumerate(cdf))
    sd = math.sqrt(max(e2 - mean ** 2, 0.0))
    median = next(h for h, c in enumerate(cdf) if c >= 0.5)
    q90 = next(h for h, c in enumerate(cdf) if c >= 0.9)
    h_n = sum(1.0 / i for i in range(1, n + 1)) if n <= 200000 else \
        math.log(n) + 0.5772156649 + 1.0 / (2 * n)
    mean_depth = 2 * h_n - 4 + 2.0 / n  # root depth 0 convention of exp139
    centre = 4.311 * math.log(n) - 1.953 * math.log(math.log(n))
    print(f"n={n} height_mean={mean:.4f} median={median} q90={q90} "
          f"sd={sd:.4f} mean_depth={mean_depth:.4f} "
          f"ratio={mean/mean_depth:.4f} centre={centre:.4f} "
          f"correction={mean-centre:.4f}", flush=True)
    return mean


def main():
    t0 = time.time()
    if "--smoke" in sys.argv:
        cdfs = exact_cdfs(2000, [100, 1000, 2000])
        for n in (100, 1000, 2000):
            summarize(n, cdfs[n])
        print(f"elapsed={time.time()-t0:.2f}s")
        return
    cdfs = exact_cdfs(2000000, TARGETS)
    means = {}
    for n in TARGETS:
        means[n] = summarize(n, cdfs[n])
    print(f"increment_200k_to_2M={means[2000000]-means[200000]:.4f}")
    print(f"increment_100k_to_1M={means[1000000]-means[100000]:.4f}")
    print(f"elapsed={time.time()-t0:.2f}s")


if __name__ == "__main__":
    main()
