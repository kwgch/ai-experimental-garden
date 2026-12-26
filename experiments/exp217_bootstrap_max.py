"""exp217: bootstrap works for the mean, breaks for the max.

Centre check: sample size n=200 positions, resample n with replacement.
Distinct fraction and atom probability are bounded indicator means;
bootstrap-max gap is scaled by n (heavy-ish mixture: atom at 0 plus
exponential tail, so report mean gap and variance ratio separately,
not just the mean). Conditional bootstrap-max moments are computed
exactly from order statistics: P(M* = x_(j)) = (j/n)^n - ((j-1)/n)^n.
Alternatives: (i) CLT universality - bootstrap calibrated for max too
(no atom, 95% coverage, variance ratio 1); (ii) distinct fraction
near 1. Robustness: Exp(1) samples (non-uniform upper tail density).
"""
import sys

import numpy as np

N = 200


def boot_max_pmf(n):
    j = np.arange(1, n + 1)
    return (j / n) ** n - ((j - 1) / n) ** n


def boot_max_moments(sorted_samples):
    """Exact conditional mean/var of bootstrap max per sample row."""
    n = sorted_samples.shape[1]
    p = boot_max_pmf(n)
    mean = sorted_samples @ p
    var = (sorted_samples ** 2) @ p - mean ** 2
    return mean, var


def distinct_and_atom(trials, seed, n=N):
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n, size=(trials, n))
    draws.sort(axis=1)
    distinct = 1 + (np.diff(draws, axis=1) > 0).sum(axis=1)
    atom = (draws == 0).any(axis=1)  # a fixed element (the max) included
    return distinct / n, atom


def uniform_run(trials, seed, n=N):
    rng = np.random.default_rng(seed)
    x = np.sort(rng.random((trials, n)), axis=1)
    bmean, bvar = boot_max_moments(x)
    gap_n = n * (x[:, -1] - bmean)
    true_var_max = n / ((n + 1) ** 2 * (n + 2))
    var_ratio = bvar / true_var_max
    samp_mean = x.mean(axis=1)
    samp_var0 = x.var(axis=1)  # ddof=0: bootstrap var of mean = this / n
    mean_var_ratio = samp_var0 / (1 / 12)
    cover_mean = np.abs(samp_mean - 0.5) <= 1.96 * np.sqrt(samp_var0 / n)
    # bootstrap percentile interval for the endpoint 1: q975 of M*
    cdf = (np.arange(1, n + 1) / n) ** n
    j975 = int(np.searchsorted(cdf, 0.975))  # 0-based index into sorted x
    cover_max = (x[:, j975] >= 1.0)
    def se(a):
        return a.std(ddof=1) / np.sqrt(len(a))
    print(f"uniform n={n} trials={trials}: gap_n mean={gap_n.mean():.4f} "
          f"SE={se(gap_n):.4f} median={np.median(gap_n):.4f} "
          f"var_ratio mean={var_ratio.mean():.4f} SE={se(var_ratio):.4f} "
          f"mean_var_ratio={mean_var_ratio.mean():.4f} "
          f"SE={se(mean_var_ratio):.4f} cover_mean={cover_mean.mean():.4f} "
          f"cover_max={cover_max.mean():.4f} j975={j975 + 1} "
          f"sample_max_mean={x[:, -1].mean():.5f}", flush=True)
    return gap_n.mean()


def exp_run(trials, seed, n=N):
    rng = np.random.default_rng(seed)
    x = np.sort(rng.exponential(size=(trials, n)), axis=1)
    bmean, bvar = boot_max_moments(x)
    gap = x[:, -1] - bmean
    se = gap.std(ddof=1) / np.sqrt(trials)
    print(f"exp n={n} trials={trials}: gap mean={gap.mean():.4f} SE={se:.4f} "
          f"median={np.median(gap):.4f} boot_var_mean={bvar.mean():.4f} "
          f"sample_max_mean={x[:, -1].mean():.4f}", flush=True)


def main():
    smoke = "--smoke" in sys.argv
    trials = 2000 if smoke else 20000
    frac, atom = distinct_and_atom(trials, 217001)
    se_f = frac.std(ddof=1) / np.sqrt(trials)
    se_a = atom.std(ddof=1) / np.sqrt(trials)
    exact = 1 - (1 - 1 / N) ** N
    print(f"distinct_frac={frac.mean():.5f} SE={se_f:.5f} exact={exact:.5f} "
          f"atom={atom.mean():.5f} SE={se_a:.5f}", flush=True)
    uniform_run(trials, 217002)
    uniform_run(trials // 2, 217003)
    exp_run(trials, 217004)


if __name__ == "__main__":
    main()
