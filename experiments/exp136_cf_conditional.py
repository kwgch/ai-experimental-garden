"""exp136 (follow-up, Uncertainty137): conditional next digit in CF.

exp133 found P(next=1 | current>=10)=0.488 vs unconditional 0.415.
Mechanism: current digit >=K means x <= 1/K.  For small x, y=1/x is
large and its fractional part is nearly uniform on (0,1), so the next
digit is 1 iff frac(y) > 1/2, giving limit 1/2 from below.  With
nearly constant density near x=0,
  P(next=1 | cur>=K) ~ ln((K+1)/(K+0.5)) / ln((K+1)/K),
which is 0.464 (K=3), 0.488 (K=10), 0.4987 (K=100), 0.4999 (K=1000).
Exact Gauss-measure value is also summed as a series for comparison.
Robustness: uniform x conditioned on x<0.1 should give the same value,
since the mechanism is small-x geometry, not the invariant measure.
"""
import math
import random
import time

BINS = [(1, 1), (2, 2), (3, 9), (10, 99), (100, 999), (1000, None)]
THRESHOLDS = [2, 3, 10, 100, 1000]


def approx_formula(k):
    return math.log((k + 1) / (k + 0.5)) / math.log((k + 1) / k)


def exact_gauss(k, terms=200000):
    """P(next=1 | cur>=k) under Gauss measure, series + tail approx."""
    num = 0.0
    for m in range(k, k + terms):
        # x in (1/(m+1), 1/(m+0.5)) gives cur=m, next=1
        num += math.log((1 + 1 / (m + 0.5)) / (1 + 1 / (m + 1)))
    tail_k = k + terms
    num += approx_formula(tail_k) * math.log((tail_k + 1) / tail_k)
    den = math.log((k + 1) / k)  # ln2 cancels: P(cur>=k)=log2((k+1)/k)
    return num / den


def collect(orbits, steps, seed):
    rng = random.Random(seed)
    # per bin: [total, next==1, next<=2, next>=10]
    bins = [[0, 0, 0, 0] for _ in BINS]
    for _ in range(orbits):
        x = 2.0 ** rng.random() - 1.0  # Gauss measure initial value
        prev = None
        for _ in range(steps):
            if x <= 0.0:
                break
            y = 1.0 / x
            a = int(y)
            x = y - a
            if prev is not None:
                for i, (lo, hi) in enumerate(BINS):
                    if prev >= lo and (hi is None or prev <= hi):
                        b = bins[i]
                        b[0] += 1
                        b[1] += a == 1
                        b[2] += a <= 2
                        b[3] += a >= 10
                        break
            prev = a
    return bins


def suffix(bins, k):
    tot = [0, 0, 0, 0]
    for (lo, hi), b in zip(BINS, bins):
        if lo >= k:
            for j in range(4):
                tot[j] += b[j]
    return tot


def report(bins, label):
    total = [sum(b[j] for b in bins) for j in range(4)]
    print(f"{label} pairs={total[0]} P(next=1)={total[1]/total[0]:.5f} "
          f"P(next>=10)={total[3]/total[0]:.5f}")
    out = {}
    for k in THRESHOLDS:
        t = suffix(bins, k)
        p1 = t[1] / t[0]
        se = math.sqrt(p1 * (1 - p1) / t[0])
        out[k] = p1
        print(f"{label} K>={k} count={t[0]} P(next=1)={p1:.5f} SE={se:.5f} "
              f"P(next<=2)={t[2]/t[0]:.5f} P(next>=10)={t[3]/t[0]:.5f} "
              f"approx={approx_formula(k):.5f} exact={exact_gauss(k):.5f}")
    print(f"{label} diff K100-K3={out[100]-out[3]:.5f}")
    return out


def main():
    t0 = time.time()
    bins = collect(20000, 200, seed=136136)
    report(bins, "main")
    bins2 = collect(8000, 200, seed=999136)
    report(bins2, "rep")
    # robustness: uniform x conditioned on x<0.1 (first digit >=10)
    rng = random.Random(136999)
    trials = 300000
    hit = 0
    for _ in range(trials):
        x = 0.1 * rng.random()
        if x <= 0.0:
            continue
        y = 1.0 / x
        frac = y - int(y)
        if frac > 0.5:
            hit += 1
    p = hit / trials
    print(f"uniform_cond_x<0.1 trials={trials} P(next=1)={p:.5f} "
          f"SE={math.sqrt(p*(1-p)/trials):.5f} approx={approx_formula(10):.5f}")
    print(f"elapsed={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
