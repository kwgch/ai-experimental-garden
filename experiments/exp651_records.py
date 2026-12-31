"""exp651: records in a random permutation (n=1000).

Record indicators are independent Bernoulli(1/i); count mean H_n,
last record position is uniform on 1..n. Alternative mechanism:
independent-indicator DP (exact) and log-time Poisson for gaps.
Robustness: Gaussian values (rank invariance).
"""
import math
import random
import statistics


def records_of(seq):
    pos, best = [], -math.inf
    for i, v in enumerate(seq, 1):
        if v > best:
            best = v
            pos.append(i)
    return pos


def exact_count_dist(n):
    dist = [1.0]
    for i in range(1, n + 1):
        p = 1.0 / i
        nd = [0.0] * (len(dist) + 1)
        for k, v in enumerate(dist):
            nd[k] += v * (1 - p)
            nd[k + 1] += v * p
        dist = nd
    return dist


def run(n=1000, reps=20000, seed=651):
    rng = random.Random(seed)
    counts, lasts, maxgaps = [], [], []
    base = list(range(n))
    for _ in range(reps):
        rng.shuffle(base)
        pos = records_of(base)
        counts.append(len(pos))
        lasts.append(pos[-1])
        lg = [math.log(pos[0])]
        lg += [math.log(b / a) for a, b in zip(pos, pos[1:])]
        lg.append(math.log(n / pos[-1]))
        maxgaps.append(max(lg))
    # Gaussian robustness
    gcounts = []
    for _ in range(reps // 2):
        seq = [rng.gauss(0, 1) for _ in range(n)]
        gcounts.append(len(records_of(seq)))
    dist = exact_count_dist(n)
    print(f"n={n} reps={reps}")
    print(f"count mean={statistics.fmean(counts):.4f} median={statistics.median(counts)} "
          f"sd={statistics.pstdev(counts):.4f} P>=12={sum(c >= 12 for c in counts)/reps:.4f}")
    print(f"exact DP mean={sum(k*v for k, v in enumerate(dist)):.4f} "
          f"P>=12={sum(dist[12:]):.4f} P<=6={sum(dist[:7]):.4f} P<=7={sum(dist[:8]):.4f}")
    print(f"last mean={statistics.fmean(lasts):.2f} median={statistics.median(lasts)} "
          f"P>900={sum(x > 900 for x in lasts)/reps:.4f} P<=10={sum(x <= 10 for x in lasts)/reps:.4f}")
    print(f"max log-gap mean={statistics.fmean(maxgaps):.4f} median={statistics.median(maxgaps):.4f}")
    print(f"gaussian count mean={statistics.fmean(gcounts):.4f} (reps={len(gcounts)})")


if __name__ == "__main__":
    run()
