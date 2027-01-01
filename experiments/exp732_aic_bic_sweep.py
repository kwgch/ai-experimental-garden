"""exp732 follow-up: n sweep and weak-signal arm for AIC/BIC selection.

Same exact sufficient-statistics setup as exp731.
"""
import math
import random
import statistics
import sys

KMAX = 8


def select(rss, n, pen):
    best_k, best_v = 0, None
    for k in range(KMAX + 1):
        v = n * math.log(rss[k] / n) + pen * k
        if best_v is None or v < best_v:
            best_k, best_v = k, v
    return best_k


def run(n, beta3, reps, seed):
    rng = random.Random(seed)
    beta = [1.0, 0.7, beta3, 0.0, 0.0, 0.0, 0.0, 0.0]
    mu = [math.sqrt(n) * b for b in beta]
    sel = {"AIC": [], "BIC": []}
    for _ in range(reps):
        q = rng.gammavariate((n - KMAX) / 2, 2.0)
        parts = [(rng.gauss(0, 1) + m) ** 2 for m in mu]
        rss = [0.0] * (KMAX + 1)
        s = q
        rss[KMAX] = s
        for k in range(KMAX - 1, -1, -1):
            s += parts[k]
            rss[k] = s
        sel["AIC"].append(select(rss, n, 2.0))
        sel["BIC"].append(select(rss, n, math.log(n)))
    for name, ks in sel.items():
        r = len(ks)
        print(f"n={n} beta3={beta3} {name}: P(k<3)={sum(k<3 for k in ks)/r:.4f} "
              f"P(k=3)={sum(k==3 for k in ks)/r:.4f} P(k>3)={sum(k>3 for k in ks)/r:.4f} "
              f"mean={statistics.mean(ks):.4f} median={statistics.median(ks)}")


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 40000
    for i, n in enumerate([50, 200, 1000, 10000]):
        run(n, 0.3, reps, seed=732 + i)
    for i, n in enumerate([1000, 10000]):
        run(n, 0.05, reps, seed=1732 + i)


if __name__ == "__main__":
    main()
