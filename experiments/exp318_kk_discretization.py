"""exp318 (Uncertainty318): KK residual floor under rounding to grid delta,
and alpha*(n) where P(max share > 0.5) = 0.5 for Pareto (median 1)."""
import heapq, math, random, statistics, sys

SCALE = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 318

def pareto(rng, alpha, n):
    med = 2 ** (1.0 / alpha)
    return [(1.0 - rng.random()) ** (-1.0 / alpha) / med for _ in range(n)]

def kk(vals):
    h = [-v for v in vals]
    heapq.heapify(h)
    while len(h) > 1:
        a = -heapq.heappop(h); b = -heapq.heappop(h)
        heapq.heappush(h, -(a - b))
    return -h[0] if h else 0.0

def quantiles(xs):
    s = sorted(xs)
    return (statistics.median(s), sum(s) / len(s),
            s[int(0.9 * len(s))], sum(1 for v in s if v == 0) / len(s))

def main():
    rng = random.Random(SEED)
    reps = max(200, int(4000 * SCALE))
    for n in (25, 100, 400):
        line = []
        for alpha in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
            cnt = 0; shares = []
            for _ in range(reps):
                vals = pareto(rng, alpha, n)
                sh = max(vals) / sum(vals); shares.append(sh)
                if sh > 0.5:
                    cnt += 1
            line.append((alpha, round(cnt / reps, 4),
                         round(statistics.median(shares), 4)))
        print("share>0.5 n", n, "reps", reps, line)
    reps2 = max(100, int(1000 * SCALE))
    for alpha in (0.8, 0.6):
        base = [pareto(rng, alpha, 100) for _ in range(reps2)]
        for delta in (None, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-8):
            res = []
            for vals in base:
                if delta is None:
                    res.append(kk(vals))
                else:
                    res.append(kk([round(v / delta) * delta for v in vals]))
            med, mean, q90, zerof = quantiles(res)
            print("kk alpha", alpha, "delta", delta, "reps", reps2,
                  "median", f"{med:.4g}", "mean", f"{mean:.4g}",
                  "q90", f"{q90:.4g}", "zero_frac", round(zerof, 4),
                  "median/delta", (f"{med/delta:.3g}" if delta else "-"))
    # n=400 alpha0.8 rounding robustness
    base = [pareto(rng, 0.8, 400) for _ in range(max(50, int(300 * SCALE)))]
    for delta in (None, 1e-2, 1e-4):
        res = [kk(vals if delta is None else [round(v / delta) * delta for v in vals])
               for vals in base]
        med, mean, q90, zerof = quantiles(res)
        print("kk alpha0.8 n400 delta", delta, "median", f"{med:.4g}",
              "mean", f"{mean:.4g}", "zero_frac", round(zerof, 4))

if __name__ == "__main__":
    main()
