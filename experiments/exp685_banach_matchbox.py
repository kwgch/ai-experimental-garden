"""Banach matchbox problem: two pockets, n matches each.

Pick a pocket at random (p=0.5 each) until the chosen pocket is empty.
k = matches remaining in the other pocket at discovery.
Exact: P(k) = C(2n-k, n) * 2^{-(2n-k)} for k=0..n.
Alternatives: choose proportional to remaining (negative feedback),
or biased p=0.6.
"""
import math
import random
import statistics


def exact_pmf(n):
    return [math.comb(2 * n - k, n) / 2 ** (2 * n - k) for k in range(n + 1)]


def exact_stats(n):
    pmf = exact_pmf(n)
    mean = sum(k * p for k, p in enumerate(pmf))
    cdf, median = 0.0, n
    for k, p in enumerate(pmf):
        cdf += p
        if cdf >= 0.5:
            median = k
            break
    var = sum(p * (k - mean) ** 2 for k, p in enumerate(pmf))
    return {"n": n, "mean": mean, "median": median, "sd": math.sqrt(var),
            "p0": pmf[0], "p1": pmf[1], "total": sum(pmf),
            "tail_2sqrt": sum(p for k, p in enumerate(pmf) if k > 2 * math.sqrt(n)),
            "tail_ge20": sum(pmf[20:]) if n >= 20 else 0.0}


def simulate(n=100, reps=200000, seed=685, p=0.5, proportional=False):
    rng = random.Random(seed)
    ks = []
    for _ in range(reps):
        a = b = n
        while True:
            if proportional:
                pick_a = rng.random() < a / (a + b) if a + b > 0 else rng.random() < 0.5
            else:
                pick_a = rng.random() < p
            if pick_a:
                if a == 0:
                    ks.append(b); break
                a -= 1
            else:
                if b == 0:
                    ks.append(a); break
                b -= 1
    mean = statistics.fmean(ks)
    return {"mean": mean, "median": statistics.median(ks),
            "se": statistics.pstdev(ks) / math.sqrt(reps),
            "p0": sum(1 for k in ks if k == 0) / reps, "reps": reps}


def simulate_smoothed(n=100, reps=50000, seed=1, alpha=1.0):
    """Post-hoc variant: choose proportional to (remaining+alpha).

    Pure proportional (alpha=0) is degenerate: an empty pocket is never
    chosen until both are empty, so k=0 identically.
    """
    rng = random.Random(seed)
    ks = []
    for _ in range(reps):
        a = b = n
        while True:
            if rng.random() < (a + alpha) / (a + b + 2 * alpha):
                if a == 0:
                    ks.append(b); break
                a -= 1
            else:
                if b == 0:
                    ks.append(a); break
                b -= 1
    return {"alpha": alpha, "mean": statistics.fmean(ks),
            "median": statistics.median(ks), "reps": reps}


if __name__ == "__main__":
    ex = exact_stats(100)
    print("exact n=100:", {k: round(v, 6) if isinstance(v, float) else v for k, v in ex.items()})
    print("sim p=0.5:", simulate())
    print("sim proportional:", simulate(reps=100000, seed=686, proportional=True))
    print("sim p=0.6:", simulate(reps=100000, seed=687, p=0.6))
    for alpha in (0.1, 0.5, 1.0, 2.0, 5.0):
        print("smoothed:", simulate_smoothed(alpha=alpha))
    print("asymptotic mean", 2 * math.sqrt(100 / math.pi),
          "median", 0.9538725524 * 10, "p0", 1 / math.sqrt(math.pi * 100))
