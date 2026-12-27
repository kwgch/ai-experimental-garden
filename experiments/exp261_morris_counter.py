"""exp261: Morris approximate counter - unbiased mean, wild median/tails?

Counter X increments with prob a^-X per event. Estimator (a^X-1)/(a-1)
is unbiased for n, relative variance -> (a-1)/2. Waiting-time form:
X = number of geometric waiting times (means a^k) fitting into n events.
Centre check: event count n, base a, mean/median/sd separated (heavy tail).
"""
import numpy as np


def morris_estimates(rng, a, n, trials):
    """Return estimator/n ratios via geometric waiting times."""
    cum = np.zeros(trials)
    x = np.zeros(trials, dtype=int)
    level = 0
    while True:
        p = a ** (-level)
        wait = rng.geometric(p, trials).astype(float)
        cum = cum + wait
        x += (cum <= n)
        level += 1
        if np.median(cum) > 20 * n and level > np.log(n) / np.log(a) + 30:
            break
        if level > 10000:
            break
    est = (a ** x - 1.0) / (a - 1.0)
    return est / n, x


def report(name, r):
    se = r.std(ddof=1) / np.sqrt(len(r))
    print(f"{name}: mean={r.mean():.4f} (SE={se:.4f}) median={np.median(r):.4f} "
          f"sd={r.std(ddof=1):.4f} q10={np.quantile(r,0.1):.4f} "
          f"q90={np.quantile(r,0.9):.4f} P(>2)={np.mean(r>2):.4f} "
          f"P(<0.5)={np.mean(r<0.5):.4f} max={r.max():.2f}")
    return r


def main():
    rng = np.random.default_rng(261)
    r, x = morris_estimates(rng, 2.0, 10000, 20000)
    report("a=2 n=10000", r)
    print(f"  X mean={x.mean():.3f} median={np.median(x):.0f} "
          f"log2(n+1)={np.log2(10001):.3f} theory rel sd={np.sqrt(0.5):.4f}")
    rng2 = np.random.default_rng(1261)
    r2, _ = morris_estimates(rng2, 2.0, 10000, 20000)
    report("a=2 n=10000 seed2", r2)
    r100, _ = morris_estimates(rng, 2.0, 100, 20000)
    report("a=2 n=100", r100)
    for a in (1.5, 1.1):
        ra, xa = morris_estimates(rng, a, 10000, 20000)
        report(f"a={a} n=10000", ra)
        print(f"  X median={np.median(xa):.0f} theory rel sd={np.sqrt((a-1)/2):.4f}")
    # Morris+: average s=100 independent counters
    big, _ = morris_estimates(rng, 2.0, 10000, 2000 * 100)
    avg = big.reshape(2000, 100).mean(axis=1)
    report("Morris+ s=100 a=2 n=10000", avg)
    med = np.median(big.reshape(2000, 100), axis=1)
    report("median-of-100 a=2 n=10000", med)


if __name__ == "__main__":
    main()
