#!/usr/bin/env python3
"""Experiment 297: k-means -- separation, unequal variance split-merge,
true-init alternative, random init, high-dimension robustness, exact 1D DP.

Centre check: n, K, d, Delta, sigma stated per condition; accuracy is best
permutation matching; inertia per point; mean/median/sd/SE separated.
"""
import itertools
import math
import os
import random
import statistics

SMOKE = os.environ.get("SMOKE") == "1"


def dist2(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b))


def lloyd(points, centers, max_iter=100):
    K = len(centers)
    dim = len(points[0])
    labels = [-1] * len(points)
    for _ in range(max_iter):
        changed = False
        sums = [[0.0] * dim for _ in range(K)]
        counts = [0] * K
        for i, p in enumerate(points):
            best_j, best_d = 0, None
            for c in range(K):
                cen = centers[c]
                d = 0.0
                for t in range(dim):
                    diff = p[t] - cen[t]
                    d += diff * diff
                if best_d is None or d < best_d:
                    best_d, best_j = d, c
            if best_j != labels[i]:
                labels[i] = best_j
                changed = True
            counts[best_j] += 1
            s = sums[best_j]
            for t in range(dim):
                s[t] += p[t]
        centers = [[sums[c][t] / counts[c] for t in range(dim)]
                   if counts[c] else list(centers[c]) for c in range(K)]
        if not changed:
            break
    inertia = sum(dist2(p, centers[labels[i]]) for i, p in enumerate(points))
    return centers, labels, inertia


def kmeanspp(points, K, rng):
    centers = [list(rng.choice(points))]
    idx = [points.index(centers[0])] if False else None
    while len(centers) < K:
        d2 = [min(dist2(p, c) for c in centers) for p in points]
        total = sum(d2)
        if total == 0:
            centers.append(list(rng.choice(points)))
            continue
        r = rng.random() * total
        acc = 0.0
        for p, w in zip(points, d2):
            acc += w
            if acc >= r:
                centers.append(list(p))
                break
    return centers


def accuracy(labels, truth, K):
    best = 0
    for perm in itertools.permutations(range(K)):
        ok = sum(1 for l, t in zip(labels, truth) if perm[l] == t)
        best = max(best, ok)
    return best / len(labels)


def summary(name, xs):
    n = len(xs)
    sd = statistics.pstdev(xs) if n > 1 else 0.0
    print(f"{name}: mean={statistics.fmean(xs):.4f} median={statistics.median(xs):.4f} "
          f"sd={sd:.4f} SE={sd / math.sqrt(n):.4f} n={n}")
    return statistics.fmean(xs)


def gen_square(rng, delta, per=250, d=2):
    centers = [[0.0] * d, [delta] + [0.0] * (d - 1),
               [0.0, delta] + [0.0] * (d - 2), [delta, delta] + [0.0] * (d - 2)]
    points, truth = [], []
    for ci, c in enumerate(centers):
        for _ in range(per):
            points.append([rng.gauss(mu, 1.0) for mu in c])
            truth.append(ci)
    return points, truth, centers


def square_condition(delta, reps, seed, d=2):
    rng = random.Random(seed)
    accs, iners, seps, distinct = [], [], [], []
    for _ in range(reps):
        points, truth, true_centers = gen_square(rng, delta, d=d)
        seed_centers = kmeanspp(points, 4, rng)
        # distinct true clusters among seeds: nearest true centre
        near = {min(range(4), key=lambda c: dist2(s, true_centers[c]))
                for s in seed_centers}
        distinct.append(len(near))
        centers, labels, inertia = lloyd(points, seed_centers)
        accs.append(accuracy(labels, truth, 4))
        iners.append(inertia / len(points))
        # estimated separation: mean pairwise centre distance / true mean
        est = statistics.fmean(dist2(centers[i], centers[j]) ** 0.5
                               for i in range(4) for j in range(i + 1, 4))
        tru = statistics.fmean(dist2(true_centers[i], true_centers[j]) ** 0.5
                               for i in range(4) for j in range(i + 1, 4))
        seps.append(est / tru)
    print(f"-- square d={d} Delta={delta} sigma=1 K=4 n={4 * 250} reps={reps}")
    summary("accuracy", accs)
    summary("inertia_per_point", iners)
    summary("separation_ratio", seps)
    summary("seed_distinct_clusters", distinct)
    return accs, iners


def gen_unequal(rng, n=2000):
    points, truth = [], []
    specs = [(0.0, 3.0, 0.5), (8.0, 0.5, 0.25), (11.0, 0.5, 0.25)]
    for ci, (mu, sd, w) in enumerate(specs):
        for _ in range(round(n * w)):
            points.append([rng.gauss(mu, sd)])
            truth.append(ci)
    return points, truth


def true_inertia(points, truth):
    total = 0.0
    for c in range(3):
        members = [points[i][0] for i in range(len(points)) if truth[i] == c]
        mu = statistics.fmean(members)
        total += sum((x - mu) ** 2 for x in members)
    return total


def unequal_condition(reps, seed):
    rng = random.Random(seed)
    ratios_best, accs_best, ratios_true, accs_true = [], [], [], []
    for _ in range(reps):
        points, truth = gen_unequal(rng)
        ti = true_inertia(points, truth)
        best = None
        for _r in range(8):
            centers, labels, inertia = lloyd(points, kmeanspp(points, 3, rng))
            if best is None or inertia < best[2]:
                best = (centers, labels, inertia)
        ratios_best.append(best[2] / ti)
        accs_best.append(accuracy(best[1], truth, 3))
        centers, labels, inertia = lloyd(points, [[0.0], [8.0], [11.0]])
        ratios_true.append(inertia / ti)
        accs_true.append(accuracy(labels, truth, 3))
    print(f"-- unequal 1D A=N(0,9)w.5 B=N(8,.25)w.25 C=N(11,.25)w.25 K=3 n=2000 reps={reps}")
    summary("best_inertia_ratio", ratios_best)
    summary("best_accuracy", accs_best)
    summary("trueinit_inertia_ratio", ratios_true)
    summary("trueinit_accuracy", accs_true)


def random_init_condition(reps, seed):
    rng = random.Random(seed)
    ratios, success = [], 0
    for _ in range(reps):
        points, truth, _ = gen_square(rng, 6.0)
        kpp_inertias = []
        for _r in range(5):
            _, _, inertia = lloyd(points, kmeanspp(points, 4, rng))
            kpp_inertias.append(inertia)
        ref = statistics.median(kpp_inertias)
        init = [list(p) for p in rng.sample(points, 4)]
        _, _, inertia = lloyd(points, init)
        ratios.append(inertia / ref)
        if inertia <= 1.02 * ref:
            success += 1
    ratios_sorted = sorted(ratios)
    print(f"-- random init Delta=6 reps={reps} success_rate={success / reps:.4f} "
          f"q90_ratio={ratios_sorted[int(0.9 * reps) - 1]:.4f}")
    summary("random_inertia_ratio", ratios)


def dp_optimal_1d(xs, K):
    """Exact global optimum inertia and cut indices for sorted 1D points."""
    xs = sorted(xs)
    n = len(xs)
    prefix = [0.0]
    prefix2 = [0.0]
    for x in xs:
        prefix.append(prefix[-1] + x)
        prefix2.append(prefix2[-1] + x * x)

    def cost(i, j):  # xs[i:j]
        m = j - i
        s = prefix[j] - prefix[i]
        return (prefix2[j] - prefix2[i]) - s * s / m

    INF = float("inf")
    dp = [[INF] * (n + 1) for _ in range(K + 1)]
    cut = [[0] * (n + 1) for _ in range(K + 1)]
    dp[0][0] = 0.0
    for k in range(1, K + 1):
        for j in range(k, n + 1):
            for i in range(k - 1, j):
                v = dp[k - 1][i] + cost(i, j)
                if v < dp[k][j]:
                    dp[k][j] = v
                    cut[k][j] = i
    cuts, j = [], n
    for k in range(K, 0, -1):
        i = cut[k][j]
        cuts.append(i)
        j = i
    return dp[K][n], sorted(cuts)


def dp_condition(reps, seed):
    rng = random.Random(seed)
    ratios, split_merge = [], 0
    for _ in range(reps):
        points, truth = gen_unequal(rng, n=200)
        ti = true_inertia(points, truth)
        opt, cuts = dp_optimal_1d([p[0] for p in points], 3)
        ratios.append(opt / ti)
        # split-merge: a cut inside A's bulk (<4) and no cut between B and C (8..11 gap region 9..10)
        xs = sorted(p[0] for p in points)
        cut_vals = [xs[c] for c in cuts if 0 < c < len(xs)]
        if any(v < 4 for v in cut_vals) and not any(9.0 < v < 10.0 for v in cut_vals):
            split_merge += 1
    print(f"-- exact DP n=200 K=3 reps={reps} split_merge_rate={split_merge / reps:.4f}")
    summary("dp_inertia_ratio", ratios)


def main():
    reps = 20 if SMOKE else 200
    square_condition(6.0, reps, seed=29701)
    square_condition(6.0, reps, seed=29702)  # alt seed
    square_condition(3.0, reps, seed=29703)
    unequal_condition(20 if SMOKE else 200, seed=29704)
    random_init_condition(20 if SMOKE else 200, seed=29705)
    square_condition(6.0, 10 if SMOKE else 100, seed=29706, d=20)
    dp_condition(5 if SMOKE else 50, seed=29707)


if __name__ == "__main__":
    main()
