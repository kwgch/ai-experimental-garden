#!/usr/bin/env python3
"""exp500: Mondrian conformal vs covariate/label shift (exp499 follow-up).

Bins by x tercile / decile. Test regimes: uniform x, Beta(2,1) x,
residual scale x1.2. Centers pre-derived by integration.
"""
import math
import random
import statistics

from exp499_conformal_conditional import conformal_k, sigma


def bin_qs(cal, nbins):
    bins = [[] for _ in range(nbins)]
    for x, r in cal:
        bins[min(nbins - 1, int(nbins * x))].append(abs(r))
    qs = []
    for b in bins:
        b.sort()
        k = min(len(b), conformal_k(len(b), 0.10))
        qs.append(b[k - 1])
    return qs


def evaluate(qs, nbins, test):
    hit = 0
    width = 0.0
    for x, r in test:
        q = qs[min(nbins - 1, int(nbins * x))]
        width += 2 * q
        if abs(r) <= q:
            hit += 1
    return hit / len(test), width / len(test)


def main(trials=200, n_cal=2997, n_test=3000, seed=500):
    rng = random.Random(seed)
    agg = {}
    edge_top, edge_bot = [], []
    for _ in range(trials):
        cal = []
        for _ in range(n_cal):
            x = rng.random()
            cal.append((x, sigma(x) * rng.gauss(0.0, 1.0)))
        absres = sorted(abs(r) for _, r in cal)
        q_marg = absres[conformal_k(n_cal, 0.10) - 1]
        regimes = {
            "uniform": [(lambda x: x)(rng.random()) for _ in range(n_test)],
            "beta21": [math.sqrt(rng.random()) for _ in range(n_test)],
        }
        tests = {}
        for name, xs in regimes.items():
            tests[name] = [(x, sigma(x) * rng.gauss(0.0, 1.0)) for x in xs]
        tests["scale12"] = [(x, 1.2 * r) for x, r in tests["uniform"]]
        methods = {"marginal": ([q_marg], 1),
                   "mond3": (bin_qs(cal, 3), 3),
                   "mond10": (bin_qs(cal, 10), 10)}
        for mname, (qs, nb) in methods.items():
            for rname, test in tests.items():
                cov, wid = evaluate(qs, nb, test)
                agg.setdefault((mname, rname), []).append((cov, wid))
        qs3 = methods["mond3"][0]
        for j in range(3):
            sub = [(x, r) for x, r in tests["uniform"]
                   if min(2, int(3 * x)) == j]
            cov_j, _ = evaluate(qs3, 3, sub)
            agg.setdefault((f"mond3bin{j}", "uniform"), []).append((cov_j, 0.0))
        # pointwise coverage near top edge of bin0 (x in [0.30,1/3]) vs bottom
        q0 = methods["mond3"][0][0]
        for band, store in (((0.30, 1 / 3), edge_top), ((0.0, 0.033), edge_bot)):
            hit = 0
            m = 1000
            for _ in range(m):
                x = band[0] + (band[1] - band[0]) * rng.random()
                if abs(sigma(x) * rng.gauss(0.0, 1.0)) <= q0:
                    hit += 1
            store.append(hit / m)
    for (mname, rname), vals in sorted(agg.items()):
        cov = statistics.fmean(v[0] for v in vals)
        wid = statistics.fmean(v[1] for v in vals)
        se = statistics.pstdev([v[0] for v in vals]) / math.sqrt(len(vals))
        print(f"{mname:9s} {rname:8s} cov={cov:.4f} (se {se:.4f}) width={wid:.4f}")
    print(f"mond3 bin0 edge cov: bottom={statistics.fmean(edge_bot):.4f} "
          f"top={statistics.fmean(edge_top):.4f}")


if __name__ == "__main__":
    main()
