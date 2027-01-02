"""exp823: Van Eck sequence, mean/median separation (transfer B x H).

a(0)=seed; a(n) = distance from n-1 back to the previous occurrence of
a(n-1), or 0 if a(n-1) has never occurred before.
Identities checked: zeros correspond to first occurrences (zero count
~ distinct count); sum of a = sum over values of (last-first) span.
"""
import statistics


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


def van_eck_bruteforce(n, seed=0):
    a = [seed]
    while len(a) < n:
        x = a[-1]
        gap = 0
        for j in range(len(a) - 2, -1, -1):
            if a[j] == x:
                gap = len(a) - 1 - j
                break
        a.append(gap)
    return a[:n]


def summarize(a):
    n = len(a)
    zeros = sum(1 for x in a if x == 0)
    distinct = len(set(a))
    mean = sum(a) / n
    med = statistics.median(a)
    mx = max(a)
    # span identity: sum over values of (last occurrence - first occurrence)
    first, lastpos = {}, {}
    for i, x in enumerate(a):
        if x not in first:
            first[x] = i
        lastpos[x] = i
    span_sum = sum(lastpos[x] - first[x] for x in first)
    return dict(n=n, zeros=zeros, zero_frac=zeros / n, distinct=distinct,
                distinct_frac=distinct / n, mean=mean, median=med,
                mean_over_median=mean / med if med else float("inf"),
                max=mx, max_over_n=mx / n, argmax=a.index(mx),
                p_gt_100=sum(1 for x in a if x > 100) / n,
                p_gt_1000=sum(1 for x in a if x > 1000) / n,
                sum_a=sum(a), span_sum=span_sum)


def main():
    for n, seed in [(100_000, 0), (1_000_000, 0), (1_000_000, 1)]:
        s = summarize(van_eck(n, seed))
        print(f"N={n} seed={seed}")
        for k, v in s.items():
            print(f"  {k}={v}")
        p0 = s["zero_frac"]
        alt_mean = (1 - p0) / p0
        print(f"  iid_geometric_alt_mean={alt_mean:.4f} "
              f"mean/alt={s['mean'] / alt_mean:.2f}")
        # decile zero fractions (trend / noise scale)
        a = van_eck(n, seed) if n <= 100_000 else None
        if a is not None:
            dec = [sum(1 for x in a[i * n // 10:(i + 1) * n // 10] if x == 0)
                   / (n // 10) for i in range(10)]
            print("  decile_zero_frac=" + ",".join(f"{d:.4f}" for d in dec))


if __name__ == "__main__":
    main()
