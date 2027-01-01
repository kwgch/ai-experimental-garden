"""exp750 follow-up: can truncated-likelihood correction rescue the pooled
estimate (motif E), is exaggeration a function of power only (F), and do
heavy-tailed errors / heterogeneity keep the bias floor?
"""
import math
import random
import statistics

Z = 1.96


def Phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def phi(x):
    return math.exp(-x * x / 2) / math.sqrt(2 * math.pi)


def published(rng, delta, se, k, tau=0.0):
    xs = []
    while len(xs) < k:
        d = delta + (rng.gauss(0, tau) if tau else 0.0)
        x = rng.gauss(d, se)
        if x > Z * se:
            xs.append(x)
    return xs


def trunc_mle(xs, se):
    """MLE of delta given xs drawn from N(delta, se^2) truncated below at Z*se.
    Score: mean(xs) = delta + se*lambda((Z*se-delta)/se); solve by bisection."""
    m = statistics.fmean(xs)
    lo, hi = m - 5 * se, m
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        a = (Z * se - mid) / se
        pred = mid + se * phi(a) / max(1 - Phi(a), 1e-300)
        if pred < m:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def fisher_se(delta, se, k):
    """SE of trunc MLE from Fisher information of truncated normal."""
    a = (Z * se - delta) / se
    lam = phi(a) / (1 - Phi(a))
    info_factor = 1 - lam * (lam - a)  # Var factor of truncated / se^2... see below
    # d(mean)/d(delta) = 1 - lam*(lam-a); Var(x|pub)=se^2*(1+a*lam-lam^2)
    dmean = 1 - lam * (lam - a)
    var = se * se * (1 + a * lam - lam * lam)
    return math.sqrt(var / k) / dmean


def main():
    rng = random.Random(750)
    delta, se = 0.2, 0.1
    # correction rescue at k=20
    raw, cor, cover_raw, cover_cor, metas = [], [], 0, 0, 4000
    for _ in range(metas):
        xs = published(rng, delta, se, 20)
        m = statistics.fmean(xs)
        c = trunc_mle(xs, se)
        raw.append(m)
        cor.append(c)
        if abs(m - delta) < Z * se / math.sqrt(20):
            cover_raw += 1
        if abs(c - delta) < Z * fisher_se(c, se, 20):
            cover_cor += 1
    print(f"rescue k=20 raw_mean={statistics.fmean(raw):.4f} raw_median={statistics.median(raw):.4f} "
          f"cor_mean={statistics.fmean(cor):.4f} cor_median={statistics.median(cor):.4f} "
          f"cor_sd={statistics.pstdev(cor):.4f} cover_raw={cover_raw/metas:.4f} "
          f"cover_cor={cover_cor/metas:.4f}")
    # universality: same power (delta/se=2), different scales
    for d, s in ((0.1, 0.05), (0.4, 0.2)):
        xs = []
        for _ in range(300000):
            x = rng.gauss(d, s)
            if x > Z * s:
                xs.append(x)
        print(f"univ delta={d} se={s} power={len(xs)/300000:.4f} "
              f"ratio={statistics.fmean(xs)/d:.4f} median_ratio={statistics.median(xs)/d:.4f}")
    # heavy-tailed errors: t10 scaled to variance se^2
    xs = []
    scale = se * math.sqrt(8 / 10)
    for _ in range(300000):
        t = rng.gauss(0, 1) / math.sqrt(sum(rng.gauss(0, 1) ** 2 for _ in range(10)) / 10)
        x = delta + scale * t
        if x > Z * se:
            xs.append(x)
    print(f"t10 power={len(xs)/300000:.4f} pub_mean={statistics.fmean(xs):.4f} "
          f"ratio={statistics.fmean(xs)/delta:.4f} pub_median={statistics.median(xs):.4f}")
    # heterogeneity bias floor at k=50
    pooled = []
    for _ in range(4000):
        xs = published(rng, delta, se, 50, tau=0.1)
        pooled.append(statistics.fmean(xs))
    print(f"tau0.1 k=50 pooled_mean={statistics.fmean(pooled):.4f} "
          f"pooled_median={statistics.median(pooled):.4f} bias={statistics.fmean(pooled)-delta:.4f}")


if __name__ == "__main__":
    main()
