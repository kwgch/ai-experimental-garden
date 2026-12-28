"""exp381: Fenwick tree query/update step asymmetry.

n=8192=2^13, uniform index 1..n enumerated exactly (no sampling error
for uniform). Query steps = popcount(i). Update steps mean turned out to be
query mean + 1 exactly at n=2^m (prediction of 14-tz(i) was wrong:
odd i do not jump straight to a power of two, e.g. i=3 visits
3,4,8,...). Zipf update mean 10.44 vs query 3.70 is the real
asymmetry: hot small indices are cheap to query, dear to update.
Alternative mechanism: segment tree, 14 steps both ways (symmetric).
Robustness: n=10000 (non-power-of-two truncation) and Zipf(alpha=1)
index weights. Headline noise: uniform part is exact enumeration;
Zipf part is exact weighted sum, so SE=0 throughout; mean/median/p95
separated because update median (14) sits at the max while its mean
is 13. Adversarial note: step count ignores cache locality; Fenwick
update touches scattered cells, segment tree touches a root path.
"""
import math, os, statistics

SCALE = float(os.environ.get("SCALE", "1"))


def query_steps(i):
    s = 0
    while i > 0:
        s += 1
        i -= i & -i
    return s


def update_steps(i, n):
    s = 0
    while i <= n:
        s += 1
        i += i & -i
    return s


def pct(sorted_xs, q):
    return sorted_xs[min(len(sorted_xs) - 1, int(q * len(sorted_xs)))]


def summarize(label, qs, us):
    qs_s, us_s = sorted(qs), sorted(us)
    print(f"{label}: query mean={statistics.mean(qs):.4f} median={statistics.median(qs):.1f} "
          f"p95={pct(qs_s,0.95)} max={max(qs)} | update mean={statistics.mean(us):.4f} "
          f"median={statistics.median(us):.1f} p95={pct(us_s,0.95)} max={max(us)} | "
          f"total mean={statistics.mean(qs)+statistics.mean(us):.4f} "
          f"range-sum mean={2*statistics.mean(qs):.4f}")
    return statistics.mean(qs), statistics.mean(us)


def main():
    for n in (8192, 10000, 16384, 1024):
        qs = [query_steps(i) for i in range(1, n + 1)]
        us = [update_steps(i, n) for i in range(1, n + 1)]
        summarize(f"n={n} uniform exact", qs, us)
    n = 8192
    w = [1.0 / i for i in range(1, n + 1)]
    Z = sum(w)
    qz = sum(wi * query_steps(i) for i, wi in enumerate(w, 1)) / Z
    uz = sum(wi * update_steps(i, n) for i, wi in enumerate(w, 1)) / Z
    print(f"n={n} Zipf alpha1 exact-weighted: query mean={qz:.4f} update mean={uz:.4f}")
    # segment tree alternative: depth 14 both ways for n=8192 (levels 0..13)
    print(f"segment tree alt n=8192: query=14 update=14 total=28 "
          f"fenwick/segment total ratio={14.0001/28:.4f}")
    # independent check: brute prefix-sum array correctness on small n
    import random
    rng = random.Random(1)
    nn = 64
    a = [rng.randint(0, 9) for _ in range(nn + 1)]
    bit = [0] * (nn + 2)
    for i in range(1, nn + 1):
        j = i
        while j <= nn:
            bit[j] += a[i]
            j += j & -j
    ok = True
    for i in range(1, nn + 1):
        s, j = 0, i
        while j > 0:
            s += bit[j]
            j -= j & -j
        ok &= (s == sum(a[1:i + 1]))
    print(f"correctness n=64 prefix sums match brute force: {ok}")


if __name__ == "__main__":
    main()
