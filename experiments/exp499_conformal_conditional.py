#!/usr/bin/env python3
"""exp499: split conformal marginal vs conditional coverage.

sigma(x)=0.5+2x, x~U[0,1], eps normal or t3. Nominal 90% (and 50%).
Centers pre-derived by mixture integration (see journal 2026-12-30 06:06).
"""
import math
import random
import statistics


def conformal_k(n, alpha):
    return math.ceil((n + 1) * (1 - alpha))


def sigma(x):
    return 0.5 + 2.0 * x


def draw(rng, dist):
    x = rng.random()
    if dist == "norm":
        eps = rng.gauss(0.0, 1.0)
    else:  # t3, variance 3
        eps = rng.gauss(0.0, 1.0) / math.sqrt(rng.gammavariate(1.5, 2.0 / 3.0))
    return x, sigma(x) * eps


def phi(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def true_cov(q, grid=400):
    """P(|sigma(X) eps| <= q), eps normal, by midpoint integration."""
    s = 0.0
    for i in range(grid):
        x = (i + 0.5) / grid
        s += 2 * phi(q / sigma(x)) - 1
    return s / grid


def run(dist, trials, n_cal, n_test, seed):
    rng = random.Random(seed)
    covs, widths, plug_covs = [], [], []
    terc = [[], [], []]
    terc50 = [[], [], []]
    for _ in range(trials):
        cal = [draw(rng, dist) for _ in range(n_cal)]
        absres = sorted(abs(r) for _, r in cal)
        q90 = absres[conformal_k(n_cal, 0.10) - 1]
        q50 = absres[conformal_k(n_cal, 0.50) - 1]
        sd = statistics.pstdev([r for _, r in cal])
        half = 1.644854 * sd
        hit = plug = 0
        th = [0, 0, 0]
        tn = [0, 0, 0]
        th50 = [0, 0, 0]
        for _ in range(n_test):
            x, r = draw(rng, dist)
            j = min(2, int(3 * x))
            tn[j] += 1
            if abs(r) <= q90:
                hit += 1
                th[j] += 1
            if abs(r) <= q50:
                th50[j] += 1
            if abs(r) <= half:
                plug += 1
        covs.append(hit / n_test)
        plug_covs.append(plug / n_test)
        widths.append(2 * q90)
        for j in range(3):
            terc[j].append(th[j] / tn[j])
            terc50[j].append(th50[j] / tn[j])
    m = statistics.fmean
    se = lambda v: statistics.pstdev(v) / math.sqrt(len(v))
    print(f"{dist}: marginal cov={m(covs):.4f} (se {se(covs):.4f}) "
          f"width={m(widths):.4f} (se {se(widths):.4f})")
    print(f"{dist}: tercile cov=" +
          " ".join(f"{m(terc[j]):.4f}" for j in range(3)))
    print(f"{dist}: tercile cov50=" +
          " ".join(f"{m(terc50[j]):.4f}" for j in range(3)))
    print(f"{dist}: gaussian-plugin cov={m(plug_covs):.4f} (se {se(plug_covs):.4f})")
    return m(widths)


def small_n(trials=4000, seed=49919):
    rng = random.Random(seed)
    us, widths = [], []
    for _ in range(trials):
        absres = sorted(abs(draw(rng, "norm")[1]) for _ in range(19))
        q = absres[conformal_k(19, 0.10) - 1]
        us.append(true_cov(q))
        widths.append(2 * q)
    widths.sort()
    frac80 = sum(1 for u in us if u < 0.80) / trials
    q25, q75 = widths[trials // 4], widths[3 * trials // 4]
    print(f"n_cal=19: mean true cov={statistics.fmean(us):.4f} "
          f"P(cov<0.80)={frac80:.4f} width q25={q25:.3f} q75={q75:.3f} "
          f"ratio={q75 / q25:.3f}")


if __name__ == "__main__":
    w_norm = run("norm", trials=400, n_cal=999, n_test=2000, seed=499)
    w_t3 = run("t3", trials=200, n_cal=999, n_test=2000, seed=1500)
    print(f"width ratio t3/norm={w_t3 / w_norm:.4f} "
          f"width/oracle={w_norm / 4.9346:.4f}")
    small_n()
