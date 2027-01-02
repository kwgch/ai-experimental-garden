#!/usr/bin/env python3
"""exp807: inversion count vs major index in uniform permutations.

Theory: inv mean n(n-1)/4, var n(n-1)(2n+5)/72. Major index (sum of
1-based descent positions) has the same distribution (MacMahon), yet
indicator covariance gives Cov(inv, major) = n(n-1)/8, i.e. corr ~0.044
at n=100. Pairwise-independent tournament alternative has sd ratio 4.77.
"""
import math
import random
import statistics


def inversions(perm):
    """Count inversions with a Fenwick tree over values 0..n-1."""
    n = len(perm)
    bit = [0] * (n + 1)
    inv = 0
    for i, x in enumerate(perm):
        # number of previous values <= x
        s = 0
        j = x + 1
        while j > 0:
            s += bit[j]
            j -= j & -j
        inv += i - s
        j = x + 1
        while j <= n:
            bit[j] += 1
            j += j & -j
    return inv


def major_index(perm):
    return sum(i + 1 for i in range(len(perm) - 1) if perm[i] > perm[i + 1])


def descents(perm):
    return sum(1 for i in range(len(perm) - 1) if perm[i] > perm[i + 1])


def corr(xs, ys):
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
    return num / den


def quantile(sorted_xs, q):
    return sorted_xs[min(len(sorted_xs) - 1, int(q * len(sorted_xs)))]


def run(n=100, reps=20000, seed=807):
    rng = random.Random(seed)
    invs, majors, dess = [], [], []
    base = list(range(n))
    for _ in range(reps):
        perm = base[:]
        rng.shuffle(perm)
        invs.append(inversions(perm))
        majors.append(major_index(perm))
        dess.append(descents(perm))
    # alternative mechanism: pairwise independent tournament
    pairs = n * (n - 1) // 2
    tourney = [sum(1 for _ in range(pairs) if rng.random() < 0.5)
               for _ in range(2000)]
    si = sorted(invs)
    mean = statistics.fmean(invs)
    sd = statistics.pstdev(invs)
    skew = statistics.fmean([((x - mean) / sd) ** 3 for x in invs])
    kurt = statistics.fmean([((x - mean) / sd) ** 4 for x in invs]) - 3
    print(f"n={n} reps={reps}")
    print(f"inv mean={mean:.2f} median={statistics.median(invs):.1f} "
          f"sd={sd:.2f} se_mean={sd / math.sqrt(reps):.2f}")
    print(f"inv q90={quantile(si, 0.90)} q99={quantile(si, 0.99)} "
          f"skew={skew:.4f} exkurt={kurt:.4f}")
    print(f"major mean={statistics.fmean(majors):.2f} "
          f"median={statistics.median(majors):.1f} sd={statistics.pstdev(majors):.2f}")
    print(f"corr_inv_major={corr(invs, majors):.4f}")
    print(f"descent mean={statistics.fmean(dess):.3f} sd={statistics.pstdev(dess):.3f} "
          f"corr_inv_descent={corr(invs, dess):.4f}")
    print(f"tourney mean={statistics.fmean(tourney):.2f} sd={statistics.pstdev(tourney):.2f} "
          f"sd_ratio={sd / statistics.pstdev(tourney):.3f}")
    return invs, majors


if __name__ == "__main__":
    run(100, 20000)
    # robustness: n=30
    rng = random.Random(80730)
    n, reps = 30, 20000
    invs = []
    base = list(range(n))
    for _ in range(reps):
        perm = base[:]
        rng.shuffle(perm)
        invs.append(inversions(perm))
    pairs = n * (n - 1) // 2
    tourney_sd = math.sqrt(pairs / 4)
    print(f"robust n=30 inv mean={statistics.fmean(invs):.2f} "
          f"median={statistics.median(invs):.1f} sd={statistics.pstdev(invs):.2f} "
          f"pair_sd_exact={tourney_sd:.2f} "
          f"ratio={statistics.pstdev(invs) / tourney_sd:.3f}")
