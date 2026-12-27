#!/usr/bin/env python3
"""Follow-up 302 (Uncertainty302): does k-means random-init self-repair
survive an accuracy-based success definition, or was exp300's inertia
success rate at Delta=1.5 a definition artifact?

Same generation as exp300 (square K=4, sigma=1, 125 pts/cluster,
60 datasets). True labels kept. Accuracy = best-permutation agreement.
Oracle = assignment to true centres (overlap ceiling).
Accuracy success: agreement >= oracle agreement - 0.02.
Inertia success: exp300 definition (<=1.02 * median of 5 kmeans++).
Centre check: n, K, Delta stated; rates with SE, accuracy mean/median.
"""
import itertools
import math
import os
import random
import statistics

SMOKE = os.environ.get("SMOKE") == "1"


def lloyd(points, centers, max_iter=100):
    K = len(centers)
    labels = [-1] * len(points)
    for _ in range(max_iter):
        changed = False
        sx = [0.0] * K
        sy = [0.0] * K
        counts = [0] * K
        for i, (px, py) in enumerate(points):
            best_j, best_d = 0, None
            for c in range(K):
                dx = px - centers[c][0]
                dy = py - centers[c][1]
                d = dx * dx + dy * dy
                if best_d is None or d < best_d:
                    best_d, best_j = d, c
            if best_j != labels[i]:
                labels[i] = best_j
                changed = True
            counts[best_j] += 1
            sx[best_j] += px
            sy[best_j] += py
        centers = [[sx[c] / counts[c], sy[c] / counts[c]] if counts[c]
                   else list(centers[c]) for c in range(K)]
        if not changed:
            break
    inertia = sum((px - centers[labels[i]][0]) ** 2 +
                  (py - centers[labels[i]][1]) ** 2
                  for i, (px, py) in enumerate(points))
    return inertia, labels


def kmeanspp(points, K, rng):
    centers = [list(rng.choice(points))]
    while len(centers) < K:
        d2 = [min((px - cx) ** 2 + (py - cy) ** 2 for cx, cy in centers)
              for px, py in points]
        total = sum(d2)
        r = rng.random() * total
        acc = 0.0
        for p, w in zip(points, d2):
            acc += w
            if acc >= r:
                centers.append(list(p))
                break
    return centers


def gen(rng, delta, sizes):
    centers = [(0.0, 0.0), (delta, 0.0), (0.0, delta), (delta, delta)]
    points, truth = [], []
    for lab, ((cx, cy), n) in enumerate(zip(centers, sizes)):
        for _ in range(n):
            points.append((rng.gauss(cx, 1.0), rng.gauss(cy, 1.0)))
            truth.append(lab)
    return points, truth, centers


def agreement(labels, truth, K=4):
    best = 0
    for perm in itertools.permutations(range(K)):
        agree = sum(1 for lab, tr in zip(labels, truth) if perm[lab] == tr)
        best = max(best, agree)
    return best / len(truth)


def oracle_agreement(points, truth, centers):
    labels = []
    for px, py in points:
        labels.append(min(range(4),
                          key=lambda c: (px - centers[c][0]) ** 2 +
                                        (py - centers[c][1]) ** 2))
    return agreement(labels, truth)


def condition(name, reps, seed, delta):
    rng = random.Random(seed)
    acc_r, acc_k, oracles = [], [], []
    inertia_ok = acc_ok_r = acc_ok_k = 0
    for _ in range(reps):
        points, truth, centers = gen(rng, delta, [125] * 4)
        oracle = oracle_agreement(points, truth, centers)
        oracles.append(oracle)
        ref = statistics.median(
            lloyd(points, kmeanspp(points, 4, rng))[0] for _ in range(5))
        ir, lab_r = lloyd(points, [list(p) for p in rng.sample(points, 4)])
        ik, lab_k = lloyd(points, kmeanspp(points, 4, rng))
        ar, ak = agreement(lab_r, truth), agreement(lab_k, truth)
        acc_r.append(ar)
        acc_k.append(ak)
        inertia_ok += ir <= 1.02 * ref
        acc_ok_r += ar >= oracle - 0.02
        acc_ok_k += ak >= oracle - 0.02

    def rate(ok):
        p = ok / reps
        return p, math.sqrt(p * (1 - p) / reps)
    pi, sei = rate(inertia_ok)
    pr, ser = rate(acc_ok_r)
    pk, sek = rate(acc_ok_k)
    print(f"-- {name}: Delta={delta} n=500 K=4 reps={reps}")
    print(f"oracle_agreement mean={statistics.fmean(oracles):.4f} "
          f"median={statistics.median(oracles):.4f}")
    print(f"random acc mean={statistics.fmean(acc_r):.4f} "
          f"median={statistics.median(acc_r):.4f} "
          f"sd={statistics.pstdev(acc_r):.4f}")
    print(f"kmeanspp acc mean={statistics.fmean(acc_k):.4f} "
          f"median={statistics.median(acc_k):.4f}")
    print(f"inertia_success={pi:.4f} SE={sei:.4f} "
          f"acc_success_random={pr:.4f} SE={ser:.4f} "
          f"acc_success_kpp={pk:.4f} SE={sek:.4f}")
    print(f"gap inertia-acc={pi - pr:.4f} kpp-random acc_success={pk - pr:.4f}")


def main():
    reps = 6 if SMOKE else 60
    for delta, seed in [(6.0, 30201), (3.0, 30202), (2.0, 30203), (1.5, 30204)]:
        condition("delta sweep", reps, seed, delta)
    condition("delta1.5 altseed", reps, 30214, 1.5)


if __name__ == "__main__":
    main()
