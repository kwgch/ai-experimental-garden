"""Exp084: quicksort comparison count distribution via recurrence simulation.
C_n = (n-1) + C_K + C_{n-1-K}, K uniform (random pivot) or median-of-3 rank.
Pivot-selection comparisons excluded for median-of-3 (stated in prediction).
"""
import random, statistics, math, sys

def sample_count(n, rng, median3=False):
    total = 0
    stack = [n]
    while stack:
        m = stack.pop()
        if m <= 1:
            continue
        total += m - 1
        if median3 and m >= 3:
            a, b, c = rng.sample(range(m), 3)
            k = sorted((a, b, c))[1]
        else:
            k = rng.randrange(m)
        stack.append(k)
        stack.append(m - 1 - k)
    return total

def direct_count(arr):
    """Independent direct quicksort (first-element pivot on shuffled input)."""
    if len(arr) <= 1:
        return 0
    pivot, rest = arr[0], arr[1:]
    lo = [x for x in rest if x < pivot]
    hi = [x for x in rest if x >= pivot]
    return len(rest) + direct_count(lo) + direct_count(hi)

def summarise(vals, n):
    mean = statistics.fmean(vals)
    sd = statistics.pstdev(vals)
    med = statistics.median(vals)
    skew = sum(((x - mean) / sd) ** 3 for x in vals) / len(vals) if sd else 0.0
    p_above = sum(1 for x in vals if x > mean + n) / len(vals)
    return dict(n=n, trials=len(vals), mean=mean, mean_per_n=mean / n,
                sd=sd, sd_per_n=sd / n, median=med,
                median_minus_mean_per_n=(med - mean) / n, skew=skew,
                p_above_mean_plus_n=p_above,
                se_mean_per_n=sd / math.sqrt(len(vals)) / n)

def run(seed=20261225):
    rng = random.Random(seed)
    out = {}
    for label, n, trials, med3 in [("random_n1000", 1000, 12000, False),
                                   ("median3_n1000", 1000, 12000, True),
                                   ("random_n250", 250, 20000, False)]:
        vals = [sample_count(n, rng, med3) for _ in range(trials)]
        out[label] = summarise(vals, n)
        print(label, {k: round(v, 5) if isinstance(v, float) else v
                      for k, v in out[label].items()})
    # exact mean check
    Hn = sum(1.0 / i for i in range(1, 1001))
    print("exact_mean_per_n_n1000", (2 * 1001 * Hn - 4000) / 1000)
    return out

if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 20261225)
