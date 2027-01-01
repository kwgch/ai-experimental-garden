#!/usr/bin/env python3
"""exp743: 円周上の一様点の間隔 (Dirichlet spacings)。

n 点を円周に一様に置くと n 個の間隔は Dirichlet(1,...,1)。
最大間隔平均 H_n/n、最小間隔平均 1/n^2、単一間隔は Beta(1,n-1)。
代替機構 = GEM(theta) 棒折り (最大片が定数に残る)。
頑健性 = Dirichlet alpha=0.5/2。
"""
import math
import random
import statistics


def spacings_uniform(n, rng):
    pts = sorted(rng.random() for _ in range(n))
    return [pts[(i + 1) % n] - pts[i] + (1.0 if i == n - 1 else 0.0)
            for i in range(n)]


def spacings_dirichlet(n, alpha, rng):
    xs = [rng.gammavariate(alpha, 1.0) for _ in range(n)]
    s = sum(xs)
    return [x / s for x in xs]


def gem_max(theta, rng, eps=1e-13):
    rest, best = 1.0, 0.0
    while rest > eps:
        # Beta(1, theta) = 1 - U^(1/theta)
        frac = 1.0 - rng.random() ** (1.0 / theta)
        piece = rest * frac
        if piece > best:
            best = piece
        rest -= piece
    return best


def harmonic(n):
    return sum(1.0 / k for k in range(1, n + 1))


def main():
    rng = random.Random(743)
    n, reps = 100, 200000
    maxs, mins, ratios, sumsqs, effs, counts5 = [], [], [], [], [], []
    s0s, s1s, single = [], [], []
    for _ in range(reps):
        sp = spacings_uniform(n, rng)
        mx, mn = max(sp), min(sp)
        maxs.append(mx); mins.append(mn); ratios.append(mx / mn)
        ss = sum(x * x for x in sp)
        sumsqs.append(ss); effs.append(1.0 / ss)
        counts5.append(sum(1 for x in sp if x > 5.0 / n))
        s0s.append(sp[0]); s1s.append(sp[1]); single.append(sp[0])
    print(f"n={n} reps={reps}")
    print(f"max_mean={statistics.fmean(maxs):.6f} theory_Hn/n={harmonic(n)/n:.6f}")
    print(f"max_median={statistics.median(maxs):.6f}")
    print(f"min_mean={statistics.fmean(mins):.8f} theory={1.0/n**2:.8f}")
    print(f"min_median={statistics.median(mins):.8f} theory={math.log(2)/(n*(n-1)):.8f}")
    sm, smed = statistics.fmean(single), statistics.median(single)
    print(f"single_mean={sm:.6f} single_median={smed:.6f} ratio={sm/smed:.4f}")
    print(f"sumsq_mean={statistics.fmean(sumsqs):.6f} theory={2.0/(n+1):.6f}")
    print(f"eff_mean={statistics.fmean(effs):.4f} eff_median={statistics.median(effs):.4f}")
    print(f"count_gt_5/n_mean={statistics.fmean(counts5):.4f} "
          f"theory={n*(1-5.0/n)**(n-1):.4f}")
    print(f"P_max_gt_0.05={sum(1 for x in maxs if x > 0.05)/reps:.4f}")
    print(f"P_max_le_lnn/n={sum(1 for x in maxs if x <= math.log(n)/n)/reps:.4f}")
    m0, m1 = statistics.fmean(s0s), statistics.fmean(s1s)
    cov = statistics.fmean([(a - m0) * (b - m1) for a, b in zip(s0s, s1s)])
    corr = cov / (statistics.pstdev(s0s) * statistics.pstdev(s1s))
    print(f"pair_corr={corr:.4f} theory={-1.0/(n-1):.4f}")
    rm, rmed = statistics.fmean(ratios), statistics.median(ratios)
    print(f"ratio_max_min_mean={rm:.1f} median={rmed:.1f} mean/median={rm/rmed:.2f}")

    # semicircle, n=10
    reps10 = 200000
    hit = sum(1 for _ in range(reps10)
              if max(spacings_uniform(10, rng)) > 0.5)
    print(f"semicircle_n10={hit/reps10:.5f} theory={10/512:.5f}")

    # alternative mechanism: GEM(1) stick-breaking
    g = [gem_max(1.0, rng) for _ in range(20000)]
    print(f"gem1_max_mean={statistics.fmean(g):.4f} median={statistics.median(g):.4f}")

    # robustness: Dirichlet alpha
    for alpha in (0.5, 2.0):
        ss = []
        mx = []
        for _ in range(50000):
            sp = spacings_dirichlet(n, alpha, rng)
            ss.append(sum(x * x for x in sp)); mx.append(max(sp))
        print(f"alpha={alpha} sumsq_mean={statistics.fmean(ss):.6f} "
              f"theory={(alpha+1)/(n*alpha+1):.6f} max_mean={statistics.fmean(mx):.6f}")


if __name__ == "__main__":
    main()
