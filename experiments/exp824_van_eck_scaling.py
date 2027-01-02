"""exp824: Van Eck scaling sweep (follow-up of exp823).

D(N) growth, block zero fractions, mean growth vs median, tail share
of the sum, tail slope, mex, seed robustness.
"""
import math
import statistics
from collections import Counter


def van_eck(n, seed=0):
    a = [0] * n
    if n == 0:
        return a
    a[0] = seed
    last = {}
    for i in range(n - 1):
        x = a[i]
        prev = last.get(x)
        a[i + 1] = 0 if prev is None else i - prev
        last[x] = i
    return a


def prefix_stats(a, checkpoints):
    out = {}
    seen = set()
    s = 0
    ci = 0
    cps = sorted(checkpoints)
    for i, x in enumerate(a, 1):
        seen.add(x)
        s += x
        if ci < len(cps) and i == cps[ci]:
            out[i] = dict(distinct=len(seen), mean=s / i,
                          median=statistics.median(a[:i]),
                          zero_frac=sum(1 for y in a[:i] if y == 0) / i)
            ci += 1
    return out


def main():
    n = 4_000_000
    a = van_eck(n, 0)
    cps = [10_000, 100_000, 1_000_000, 4_000_000]
    stats = prefix_stats(a, cps)
    for cp in cps:
        print(f"N={cp} " + " ".join(f"{k}={v}" for k, v in stats[cp].items()))
    slope = (math.log(stats[4_000_000]["distinct"] / stats[100_000]["distinct"])
             / math.log(40))
    print(f"D_slope_1e5_to_4e6={slope:.4f}")
    print(f"mean_ratio_4e6_over_1e5="
          f"{stats[4_000_000]['mean'] / stats[100_000]['mean']:.3f}")
    print(f"median_ratio={stats[4_000_000]['median'] / stats[100_000]['median']:.3f}")
    for lo, hi in [(900_000, 1_000_000), (3_900_000, 4_000_000)]:
        blk = a[lo:hi]
        print(f"block[{lo},{hi}) zero_frac="
              f"{sum(1 for x in blk if x == 0) / len(blk):.5f} "
              f"mean={sum(blk) / len(blk):.2f} median={statistics.median(blk)}")
    total = sum(a)
    tail_sum = sum(x for x in a if x > 1000)
    print(f"sum_share_gt1000={tail_sum / total:.4f} total={total}")
    cnt = Counter(a)
    top100 = sum(x * c for x, c in cnt.most_common(100))
    print(f"sum_share_top100_frequent={top100 / total:.4f}")
    print("most_common10=" + str(cnt.most_common(10)))
    for t in [10, 100, 1000, 10000, 100000]:
        print(f"P(a>{t})={sum(1 for x in a if x > t) / n:.6f}")
    # log-log tail slope t=100..10000 (least squares on 5 points)
    ts = [100, 316, 1000, 3162, 10000]
    ps = [sum(1 for x in a if x > t) / n for t in ts]
    xs = [math.log(t) for t in ts]
    ys = [math.log(p) for p in ps]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    slope_tail = (sum((x - mx) * (y - my) for x, y in zip(xs, ys))
                  / sum((x - mx) ** 2 for x in xs))
    print(f"tail_slope_100_10000={slope_tail:.4f} ps={ps}")
    seen = set(a)
    mex = 0
    while mex in seen:
        mex += 1
    print(f"mex={mex} distinct={len(seen)} max={max(a)}")
    for seed in [1, 2, 5]:
        b = van_eck(1_000_000, seed)
        print(f"seed={seed} zero_frac={sum(1 for x in b if x == 0) / len(b):.5f} "
              f"mean={sum(b) / len(b):.2f} median={statistics.median(b)} "
              f"max={max(b)}")


if __name__ == "__main__":
    main()
