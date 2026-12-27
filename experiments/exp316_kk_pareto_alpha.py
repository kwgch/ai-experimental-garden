"""exp316 (Uncertainty316): where does KK residual median collapse as
Pareto alpha decreases? Median=1 normalization xm=2^(-1/alpha), alpha
sweep across 1; mean=1 normalization contrast at alpha=1.05; n=400
robustness. Reports median/mean/q90 (heavy tail: mean breaks)."""
import heapq, math, os, random, statistics

SCALE = float(os.environ.get("SCALE", "1"))

def kk(a):
    h = [-x for x in a]
    heapq.heapify(h)
    while len(h) > 1:
        x = -heapq.heappop(h); y = -heapq.heappop(h)
        heapq.heappush(h, -(x - y))
    return -h[0]

def pareto(rng, alpha, xm):
    return xm * rng.random() ** (-1.0 / alpha)

def run(alpha, n, reps, rng, norm="median"):
    xm = 2.0 ** (-1.0 / alpha) if norm == "median" else (alpha - 1.0) / alpha
    res, rel, share = [], [], []
    for _ in range(reps):
        a = [pareto(rng, alpha, xm) for _ in range(n)]
        r = kk(a); s = sum(a)
        res.append(r); rel.append(r / s); share.append(max(a) / s)
    res_s = sorted(res)
    med = statistics.median(res)
    print(f"alpha={alpha} norm={norm} xm={xm:.4g} n={n} reps={reps} "
          f"resid_median {med:.6g} resid_mean {statistics.mean(res):.6g} "
          f"resid_q90 {res_s[int(0.9 * reps) - 1]:.6g} "
          f"frac_gt_0.01 {sum(1 for v in res if v > 0.01) / reps:.3f} "
          f"frac_gt_1 {sum(1 for v in res if v > 1) / reps:.3f} "
          f"rel_median {statistics.median(rel):.6g} rel_mean {statistics.mean(rel):.6g} "
          f"share_median {statistics.median(share):.4f} share_q90 {sorted(share)[int(0.9 * reps) - 1]:.4f}")
    return med, statistics.median(rel)

def main():
    rng = random.Random(20261228)
    reps = max(20, int(200 * SCALE))
    med = {}
    for alpha in (3.0, 2.0, 1.5, 1.2, 1.0, 0.8, 0.6):
        med[alpha] = run(alpha, 100, reps, rng)
    # mean-normalization contrast
    run(1.05, 100, reps, rng, norm="mean")
    run(1.2, 100, reps, rng, norm="mean")
    # n=400 robustness
    for alpha in (1.2, 0.8):
        m400 = run(alpha, 400, reps, rng)
        print(f"ratio n400/n100 alpha={alpha} resid_median {m400[0] / med[alpha][0]:.6g} "
              f"rel_median {m400[1] / med[alpha][1]:.6g}")
    # second seed headline
    rng2 = random.Random(777)
    for alpha in (1.5, 1.2, 0.8):
        run(alpha, 100, reps, rng2)

if __name__ == "__main__":
    main()
