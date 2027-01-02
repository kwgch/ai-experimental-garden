"""exp825: multiplicative persistence distribution for n = 1..1_000_000.

Exact enumeration. Persistence = number of digit-product steps to reach
a single digit. Alternative mechanism: iid-digit model (all 6 digit
positions uniform 0-9, ignoring the nonzero leading digit) predicts a
zero-product rate of 1 - 0.9**6 = 0.469 for 6-digit strings, versus the
actual 1 - 0.9**5 = 0.410. Robustness: odd numbers only (the 5 x even
collapse channel is absent).
"""
import statistics
from collections import Counter

N = 1_000_000


def digit_product(n):
    p = 1
    while n >= 10:
        n, d = divmod(n, 10)
        p *= d
        if p == 0:
            return 0
    return p * n


def persistence(n):
    steps = 0
    while n >= 10:
        n = digit_product(n)
        steps += 1
    return steps


def persistence_bruteforce(n):
    """Independent implementation via string digits."""
    steps = 0
    while len(str(n)) > 1:
        p = 1
        for ch in str(n):
            p *= int(ch)
        n = p
        steps += 1
    return steps


def main():
    counts = Counter()
    odd_counts = Counter()
    first_products = []
    max_p, argmax = -1, None
    for n in range(1, N + 1):
        p = persistence(n)
        counts[p] += 1
        if n % 2 == 1:
            odd_counts[p] += 1
        if n >= 10:
            first_products.append(digit_product(n))
        if p > max_p:
            max_p, argmax = p, n
    total = sum(counts.values())
    mean = sum(k * v for k, v in counts.items()) / total
    # median from counts
    cum, median = 0, None
    for k in sorted(counts):
        cum += counts[k]
        if cum >= (total + 1) // 2:
            median = k
            break
    print(f"n=1..{N} exact enumeration")
    for k in sorted(counts):
        print(f"  persistence={k}: {counts[k]} ({counts[k]/total:.6f})")
    print(f"mean={mean:.4f} median={median} max={max_p} smallest_argmax={argmax}")
    for k in (1, 2, 3, 4, 5, 6):
        ge = sum(v for kk, v in counts.items() if kk >= k) / total
        print(f"P(>={k})={ge:.6f}")
    print(f"P(=1)={counts[1]/total:.6f}")
    fp_mean = statistics.fmean(first_products)
    fp_median = statistics.median(first_products)
    print(f"first product: mean={fp_mean:.1f} median={fp_median} "
          f"ratio={fp_mean/fp_median if fp_median else float('inf'):.1f} "
          f"P(prod=0)={sum(1 for x in first_products if x == 0)/len(first_products):.6f}")
    odd_total = sum(odd_counts.values())
    odd_ge3 = sum(v for kk, v in odd_counts.items() if kk >= 3) / odd_total
    all_ge3 = sum(v for kk, v in counts.items() if kk >= 3) / total
    print(f"P(>=3) odd-only={odd_ge3:.6f} all={all_ge3:.6f} diff={odd_ge3-all_ge3:.6f}")
    # alternative mechanism reference values
    print(f"iid-digit model zero rate (6 positions): {1 - 0.9**6:.6f}; "
          f"actual 6-digit zero rate: {1 - 0.9**5:.6f}")
    # robustness: 5-digit cap
    c5 = Counter(persistence(n) for n in range(1, 100_001))
    t5 = sum(c5.values())
    print(f"robustness n<=100000: mean={sum(k*v for k,v in c5.items())/t5:.4f} "
          f"P(>=5)={sum(v for kk,v in c5.items() if kk>=5)/t5:.6f} max={max(c5)}")


if __name__ == "__main__":
    main()
