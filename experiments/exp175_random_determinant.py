#!/usr/bin/env python3
"""exp175: log|det| of random matrices vs row-norm product.
Predictions 1066-1073 recorded before running.
Centre check: n x n entries, n! permutation terms; mean/median/sd of
log|det| reported separately from rms|det| (heavy tail lives in |det|,
not in log|det|). Position count = n rows, orthogonalisation shrinks
each successive row: Bartlett det^2 = prod chi2_k (k=1..n).
Alternative mechanisms: row-norm product (mean log = n/2 log n, 16.9
above theory at n=32); CLT shrinkage of sd like 1/sqrt(n).
Robustness: Rademacher and Uniform(-sqrt3,sqrt3), both variance 1.
"""
import math, random, statistics, sys

def logabsdet(a):
    """Gaussian elimination with partial pivoting. Returns (log|det|, sign)."""
    n = len(a)
    a = [row[:] for row in a]
    logd, sign = 0.0, 1
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[piv][col]) < 1e-300:
            return -math.inf, 0
        if piv != col:
            a[col], a[piv] = a[piv], a[col]
            sign = -sign
        p = a[col][col]
        logd += math.log(abs(p))
        if p < 0:
            sign = -sign
        inv = 1.0 / p
        for r in range(col + 1, n):
            f = a[r][col] * inv
            if f != 0.0:
                row_r, row_c = a[r], a[col]
                for c in range(col, n):
                    row_r[c] -= f * row_c[c]
    return logd, sign

def digamma(x):
    r = 0.0
    while x < 8:
        r -= 1.0 / x
        x += 1
    inv = 1.0 / x
    inv2 = inv * inv
    return r + math.log(x) - inv / 2 - inv2 * (1 / 12 - inv2 * (1 / 120 - inv2 / 252))

def trigamma(x):
    r = 0.0
    while x < 8:
        r += 1.0 / (x * x)
        x += 1
    inv = 1.0 / x
    inv2 = inv * inv
    return r + inv + inv2 / 2 + inv * inv2 * (1 / 6 - inv2 * (1 / 30 - inv2 / 42))

def theory(n):
    mean = 0.5 * sum(digamma(k / 2) + math.log(2) for k in range(1, n + 1))
    var = 0.25 * sum(trigamma(k / 2) for k in range(1, n + 1))
    return mean, math.sqrt(var)

def gen(n, kind, rng):
    if kind == "gauss":
        return [[rng.gauss(0, 1) for _ in range(n)] for _ in range(n)]
    if kind == "rademacher":
        return [[1.0 if rng.random() < 0.5 else -1.0 for _ in range(n)]
                for _ in range(n)]
    s = math.sqrt(3)
    return [[rng.uniform(-s, s) for _ in range(n)] for _ in range(n)]

def run(n, kind, trials, rng, label=""):
    logs, signs, singular = [], 0, 0
    for _ in range(trials):
        ld, sg = logabsdet(gen(n, kind, rng))
        if sg == 0:
            singular += 1
            continue
        logs.append(ld)
        signs += 1 if sg > 0 else 0
    mean = statistics.fmean(logs)
    sd = statistics.pstdev(logs)
    se = sd / len(logs) ** 0.5
    med = statistics.median(logs)
    tm, tsd = theory(n)
    logrms = 0.5 * math.lgamma(n + 1)
    print(f"{label}{kind} n={n} trials={trials}: mean_log={mean:.4f} SE={se:.4f} "
          f"median_log={med:.4f} sd={sd:.4f} theory_mean={tm:.4f} theory_sd={tsd:.4f} "
          f"log_rms={logrms:.4f} logrms-median={logrms - med:.4f} "
          f"naive_rowprod={0.5 * n * math.log(n):.4f} "
          f"pos_rate={signs / len(logs):.4f} singular={singular}", flush=True)
    return mean, sd

def main():
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    t = lambda v: max(4, int(v * scale))
    rng = random.Random(175)
    _, sd16 = run(16, "gauss", t(1500), rng)
    m32, _ = run(32, "gauss", t(1200), rng)
    _, sd64 = run(64, "gauss", t(500), rng)
    print(f"sd_ratio_64_16={sd64 / sd16:.4f}", flush=True)
    rng2 = random.Random(1175)
    run(32, "gauss", t(300), rng2, label="altseed ")
    mr, _ = run(32, "rademacher", t(1200), rng)
    mu, _ = run(32, "uniform", t(1200), rng)
    print(f"rademacher_minus_gauss={mr - m32:.4f} uniform_minus_gauss={mu - m32:.4f}",
          flush=True)

if __name__ == "__main__":
    main()
