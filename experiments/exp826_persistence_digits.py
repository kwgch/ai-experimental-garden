"""exp826 (follow-up to exp825): multiplicative persistence vs digit length L.

Exact DP over first-product values for L = 2..12 (count L-digit strings
by digit product, then persistence = 1 + persistence(product)).
Monte Carlo for L = 15, 20, 30 (seeded, reps printed). Question: does
mean persistence peak and then collapse toward 1 as the zero-digit
probability 1 - 0.9**(L-1) takes over?
"""
import random
from collections import Counter, defaultdict

DIGIT_FACTORS = {2: (1, 0, 0, 0), 3: (0, 1, 0, 0), 4: (2, 0, 0, 0),
                 5: (0, 0, 1, 0), 6: (1, 1, 0, 0), 7: (0, 0, 0, 1),
                 8: (3, 0, 0, 0), 9: (0, 2, 0, 0)}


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


def exact_distribution(L):
    """Counts of persistence over all L-digit numbers, via product DP.

    State: exponent tuple (a,b,c,d) for product 2^a 3^b 5^c 7^d, or
    'zero' once a zero digit appears. Leading digit 1..9.
    """
    states = defaultdict(int)
    states["zero"] = 0
    for d in range(1, 10):
        key = DIGIT_FACTORS.get(d, (0, 0, 0, 0))
        states[key] += 1
    for _ in range(L - 1):
        nxt = defaultdict(int)
        for key, cnt in states.items():
            if cnt == 0:
                continue
            if key == "zero":
                nxt["zero"] += cnt * 10
                continue
            nxt["zero"] += cnt  # digit 0
            nxt[key] += cnt       # digit 1
            for d, f in DIGIT_FACTORS.items():
                nxt[tuple(key[i] + f[i] for i in range(4))] += cnt
        states = nxt
    counts = Counter()
    for key, cnt in states.items():
        if cnt == 0:
            continue
        if key == "zero":
            counts[1] += cnt
        else:
            prod = 2**key[0] * 3**key[1] * 5**key[2] * 7**key[3]
            counts[1 + persistence(prod)] += cnt
    return counts


def mc_mean(L, reps=200_000, seed=825):
    rng = random.Random(seed + L)
    counts = Counter()
    for _ in range(reps):
        digits = [rng.randint(1, 9)] + [rng.randint(0, 9) for _ in range(L - 1)]
        p = 1
        for d in digits:
            p *= d
        counts[1 + persistence(p)] += 1
    return counts


def summarize(tag, counts):
    total = sum(counts.values())
    mean = sum(k * v for k, v in counts.items()) / total
    ge2 = sum(v for k, v in counts.items() if k >= 2) / total
    ge5 = sum(v for k, v in counts.items() if k >= 5) / total
    cum, median = 0, None
    for k in sorted(counts):
        cum += counts[k]
        if cum >= (total + 1) // 2:
            median = k
            break
    print(f"{tag}: mean={mean:.4f} median={median} P(>=2)={ge2:.6f} "
          f"P(>=5)={ge5:.6f} max={max(counts)} total={total}")
    return mean, ge2, ge5


def main():
    results = {}
    for L in range(2, 13):
        results[L] = summarize(f"L={L} exact", exact_distribution(L))
    for L in (15, 20, 30):
        results[L] = summarize(f"L={L} MC reps=200000", mc_mean(L))
    peak_L = max(range(2, 13), key=lambda L: results[L][0])
    print(f"peak mean over exact L=2..12 at L={peak_L} ({results[peak_L][0]:.4f})")
    print(f"P(>=5) ratio L10/L6 = {results[10][2]/results[6][2]:.3f}")


if __name__ == "__main__":
    main()
