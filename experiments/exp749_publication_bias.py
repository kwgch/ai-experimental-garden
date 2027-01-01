"""exp749 transfer LxD: publication bias and meta-analysis coverage collapse.

Selection (L: conditioning creates an apparent effect, cf. exp729) crossed with
finite size (D: bias decays with per-study n, but pooling k biased studies
shrinks the CI around the wrong value). Estimate xhat ~ N(delta, se^2),
publish iff xhat > 1.96*se. Analytic truncated-normal values are computed
independently of the simulation and printed side by side.
"""
import math
import random
import statistics

Z = 1.96


def Phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def phi(x):
    return math.exp(-x * x / 2) / math.sqrt(2 * math.pi)


def analytic_published(delta, se, tau=0.0):
    """Power, mean, median, sd of xhat given publication (xhat > Z*se)."""
    sm = math.sqrt(se * se + tau * tau)
    a = (Z * se - delta) / sm
    tail = 1 - Phi(a)
    lam = phi(a) / tail
    mean = delta + sm * lam
    med = delta + sm * statistics.NormalDist().inv_cdf(Phi(a) + 0.5 * tail)
    sd = sm * math.sqrt(max(0.0, 1 + a * lam - lam * lam))
    return tail, mean, med, sd


def sim_published(rng, delta, se, reps, tau=0.0):
    pub = []
    for _ in range(reps):
        d = delta + (rng.gauss(0, tau) if tau else 0.0)
        x = rng.gauss(d, se)
        if x > Z * se:
            pub.append(x)
    return pub


def meta_coverage(rng, delta, se, k, metas, select=True, tau=0.0):
    """Coverage of fixed-effect 95% CI pooling k published studies."""
    cover = 0
    pooled = []
    for _ in range(metas):
        xs = []
        while len(xs) < k:
            d = delta + (rng.gauss(0, tau) if tau else 0.0)
            x = rng.gauss(d, se)
            if not select or x > Z * se:
                xs.append(x)
        m = statistics.fmean(xs)
        pooled.append(m)
        if abs(m - delta) < Z * se / math.sqrt(k):
            cover += 1
    return cover / metas, statistics.fmean(pooled), statistics.median(pooled)


def main():
    rng = random.Random(749)
    delta = 0.2
    for n in (25, 100, 400):
        se = 1 / math.sqrt(n)
        tail, mean, med, sd = analytic_published(delta, se)
        pub = sim_published(rng, delta, se, 200000)
        sm, smed = statistics.fmean(pub), statistics.median(pub)
        print(f"n={n} se={se:.3f} power_an={tail:.4f} power_sim={len(pub)/200000:.4f} "
              f"pub_mean_an={mean:.4f} pub_mean_sim={sm:.4f} ratio_sim={sm/delta:.4f} "
              f"pub_median_an={med:.4f} pub_median_sim={smed:.4f} pub_sd_an={sd:.4f} "
              f"mean_se={sd/math.sqrt(len(pub)):.5f}")
    # true effect zero
    tail, mean, med, sd = analytic_published(0.0, 0.1)
    pub = sim_published(rng, 0.0, 0.1, 400000)
    print(f"delta0 se=0.1 power_an={tail:.4f} pub_mean_an={mean:.4f} "
          f"pub_mean_sim={statistics.fmean(pub):.4f} pub_median_sim={statistics.median(pub):.4f} "
          f"npub={len(pub)}")
    # Type S: sign error share among significant, delta=0.05, se=0.1, two-sided sig
    pos = neg = 0
    for _ in range(400000):
        x = rng.gauss(0.05, 0.1)
        if x > Z * 0.1:
            pos += 1
        elif x < -Z * 0.1:
            neg += 1
    print(f"typeS delta=0.05 pos={pos} neg={neg} share={neg/(pos+neg):.4f}")
    # heterogeneity robustness
    tail, mean, med, sd = analytic_published(delta, 0.1, tau=0.1)
    pub = sim_published(rng, delta, 0.1, 200000, tau=0.1)
    print(f"tau=0.1 power_an={tail:.4f} pub_mean_an={mean:.4f} "
          f"pub_mean_sim={statistics.fmean(pub):.4f} pub_median_sim={statistics.median(pub):.4f}")
    # meta-analysis coverage vs k (selection) and publish-all alternative
    for k in (1, 5, 10, 20, 50):
        cov, pm, pmed = meta_coverage(rng, delta, 0.1, k, 20000, select=True)
        print(f"meta k={k} coverage={cov:.4f} pooled_mean={pm:.4f} pooled_median={pmed:.4f} "
              f"cov_se={math.sqrt(max(cov*(1-cov),1e-9)/20000):.4f}")
    cov, pm, pmed = meta_coverage(rng, delta, 0.1, 50, 20000, select=False)
    print(f"meta_publishall k=50 coverage={cov:.4f} pooled_mean={pm:.4f} pooled_median={pmed:.4f}")


if __name__ == "__main__":
    main()
