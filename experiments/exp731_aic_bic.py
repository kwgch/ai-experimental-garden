"""exp731: AIC vs BIC nested model selection, exact sufficient statistics.

Orthogonal design, columns norm sqrt(n), sigma=1 unknown.
RSS_k = Q + sum_{j>k} (Z_j + mu_j)^2, Q ~ chi2_{n-8}, mu_j = sqrt(n) beta_j.
Criterion: n*log(RSS_k/n) + pen*k, pen = 2 (AIC) or log n (BIC).
Alternative mechanism: known sigma, criterion RSS_k + pen*k.
Robustness: Laplace errors (variance 1) with a fixed orthogonal design,
RSS from exact projections.
"""
import math
import random
import statistics
import sys

N = 200
BETA = [1.0, 0.7, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0]
KMAX = 8


def select(rss, pen, known_sigma=False):
    best_k, best_v = 0, None
    for k in range(KMAX + 1):
        v = rss[k] + pen * k if known_sigma else N * math.log(rss[k] / N) + pen * k
        if best_v is None or v < best_v:
            best_k, best_v = k, v
    return best_k


def rss_from_parts(q, parts):
    """parts[j] = (Z_j+mu_j)^2 for j=0..7; rss[k] = q + sum_{j>=k} parts[j]."""
    rss = [0.0] * (KMAX + 1)
    s = q
    rss[KMAX] = s
    for k in range(KMAX - 1, -1, -1):
        s += parts[k]
        rss[k] = s
    return rss


def run_normal(reps, seed):
    rng = random.Random(seed)
    mu = [math.sqrt(N) * b for b in BETA]
    pens = {"AIC": 2.0, "BIC": math.log(N)}
    sel = {name: [] for name in pens}
    sel_known_aic = []
    for _ in range(reps):
        q = rng.gammavariate((N - KMAX) / 2, 2.0)
        parts = [(rng.gauss(0, 1) + m) ** 2 for m in mu]
        rss = rss_from_parts(q, parts)
        for name, pen in pens.items():
            sel[name].append(select(rss, pen))
        sel_known_aic.append(select(rss, 2.0, known_sigma=True))
    return sel, sel_known_aic


def orthogonal_design(rng):
    cols = []
    for _ in range(KMAX):
        v = [rng.gauss(0, 1) for _ in range(N)]
        for u in cols:
            d = sum(a * b for a, b in zip(v, u))
            v = [a - d * b for a, b in zip(v, u)]
        norm = math.sqrt(sum(a * a for a in v))
        cols.append([a / norm for a in v])
    return cols


def run_laplace(reps, seed):
    rng = random.Random(seed)
    cols = orthogonal_design(rng)
    scale = 1.0 / math.sqrt(2)  # Laplace variance 2*scale^2 = 1
    sel = []
    for _ in range(reps):
        eps = []
        for _ in range(N):
            u = rng.random() - 0.5
            eps.append(-scale * math.copysign(math.log(1 - 2 * abs(u)), u))
        proj = []
        for j, col in enumerate(cols):
            a = math.sqrt(N) * BETA[j] + sum(c * e for c, e in zip(col, eps))
            proj.append(a * a)
        total = sum(e * e for e in eps) + sum(
            N * b * b + 2 * math.sqrt(N) * b * (sum(c * e for c, e in zip(cols[j], eps)))
            for j, b in enumerate(BETA) if b)
        # rss[k] = total - sum_{j<k} proj[j]; total = ||y||^2
        rss = [total - sum(proj[:k]) for k in range(KMAX + 1)]
        sel.append(select(rss, 2.0))
    return sel


def report(name, sel):
    n = len(sel)
    over = sum(1 for k in sel if k > 3) / n
    under = sum(1 for k in sel if k < 3) / n
    exact = sum(1 for k in sel if k == 3) / n
    ge5 = sum(1 for k in sel if k >= 5) / n
    se = math.sqrt(over * (1 - over) / n)
    print(f"{name}: reps={n} P(k<3)={under:.4f} P(k=3)={exact:.4f} "
          f"P(k>3)={over:.4f} (SE {se:.4f}) P(k>=5)={ge5:.4f} "
          f"mean={statistics.mean(sel):.4f} median={statistics.median(sel)} "
          f"dist={[round(sel.count(k)/n,4) for k in range(KMAX+1)]}")
    return over


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 60000
    lap_reps = int(sys.argv[2]) if len(sys.argv) > 2 else 10000
    sel, known = run_normal(reps, seed=731)
    over_aic = report("AIC normal", sel["AIC"])
    report("BIC normal", sel["BIC"])
    over_known = report("AIC known-sigma", known)
    print(f"known-sigma diff: {abs(over_known - over_aic):.4f}")
    lap = run_laplace(lap_reps, seed=1731)
    over_lap = report("AIC Laplace", lap)
    print(f"Laplace diff vs normal AIC: {abs(over_lap - over_aic):.4f}")


if __name__ == "__main__":
    main()
