#!/usr/bin/env python3
"""Follow-up 300 (Uncertainty299): where does k-means random-init
self-repair break? Separation Delta sweep, size imbalance, K too large,
outliers (kmeans++ D2 seeding vs random init).

Square K=4, d=2, sigma=1. Success: inertia <= 1.02 * median of 5
kmeans++ runs on the same dataset (exp297 definition).
Centre check: n, K, Delta, sizes stated; success rates with SE.
"""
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
    inertia = 0.0
    for i, (px, py) in enumerate(points):
        dx = px - centers[labels[i]][0]
        dy = py - centers[labels[i]][1]
        inertia += dx * dx + dy * dy
    return inertia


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


def gen(rng, delta, sizes, outliers=0):
    centers = [(0.0, 0.0), (delta, 0.0), (0.0, delta), (delta, delta)]
    points = []
    for (cx, cy), n in zip(centers, sizes):
        for _ in range(n):
            points.append((rng.gauss(cx, 1.0), rng.gauss(cy, 1.0)))
    for _ in range(outliers):
        ang = rng.uniform(0, 2 * math.pi)
        rad = rng.uniform(15.0, 25.0)
        points.append((delta / 2 + rad * math.cos(ang),
                       delta / 2 + rad * math.sin(ang)))
    return points


def condition(name, reps, seed, delta, sizes, k_fit=4, outliers=0):
    rng = random.Random(seed)
    rand_ok = kpp_ok = 0
    rand_ratio, kpp_ratio = [], []
    for _ in range(reps):
        points = gen(rng, delta, sizes, outliers)
        ref = statistics.median(
            lloyd(points, kmeanspp(points, k_fit, rng)) for _ in range(5))
        init_r = [list(p) for p in rng.sample(points, k_fit)]
        ir = lloyd(points, init_r)
        ik = lloyd(points, kmeanspp(points, k_fit, rng))
        rand_ratio.append(ir / ref)
        kpp_ratio.append(ik / ref)
        rand_ok += ir <= 1.02 * ref
        kpp_ok += ik <= 1.02 * ref
    def rate(ok):
        p = ok / reps
        return p, math.sqrt(p * (1 - p) / reps)
    pr, ser = rate(rand_ok)
    pk, sek = rate(kpp_ok)
    print(f"-- {name}: Delta={delta} sizes={sizes} Kfit={k_fit} outliers={outliers} reps={reps}")
    print(f"random success={pr:.4f} SE={ser:.4f} ratio_median={statistics.median(rand_ratio):.4f} "
          f"ratio_mean={statistics.fmean(rand_ratio):.4f}")
    print(f"kmeanspp success={pk:.4f} SE={sek:.4f} ratio_median={statistics.median(kpp_ratio):.4f} "
          f"ratio_mean={statistics.fmean(kpp_ratio):.4f}")
    print(f"diff kpp-random={pk - pr:.4f} random-kpp={pr - pk:.4f}")
    return pr, pk


def main():
    reps = 8 if SMOKE else 60
    for delta, seed in [(6.0, 30001), (3.0, 30002), (2.0, 30003), (1.5, 30004)]:
        condition(f"delta sweep", reps, seed, delta, [125] * 4)
    condition("delta2 altseed", reps, 30013, 2.0, [125] * 4)
    condition("imbalance", reps, 30005, 4.0, [700, 100, 100, 100])
    condition("k too large", reps, 30006, 4.0, [125] * 4, k_fit=6)
    condition("outliers 1pct", reps, 30007, 4.0, [250] * 4, outliers=10)


if __name__ == "__main__":
    main()
