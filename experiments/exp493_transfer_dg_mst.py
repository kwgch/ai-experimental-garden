"""exp493 transfer D x G: finite-size deficit of mean-field MST total cost.

Complete graph, iid Uniform[0,1] edge weights, Kruskal. E[MST] -> zeta(3).
Motif D (finite-size correction as power-law deficit) bet on motif G
(extreme selection) substrate: deficit exponent, max edge (connectivity
threshold), max degree, leaves, sd scaling.
"""
import json, math, random, statistics

ZETA3 = 1.2020569031595942

def kruskal(n, rng, dist="uniform"):
    if dist == "uniform":
        edges = [(rng.random(), i, j) for i in range(n) for j in range(i + 1, n)]
    else:
        edges = [(rng.expovariate(1.0), i, j) for i in range(n) for j in range(i + 1, n)]
    edges.sort()
    parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    total, weights, deg = 0.0, [], [0] * n
    for w, i, j in edges:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj
            total += w
            weights.append(w)
            deg[i] += 1
            deg[j] += 1
            if len(weights) == n - 1:
                break
    return total, weights, deg

def trial_stats(n, trials, seed):
    rng = random.Random(seed)
    totals, maxes, maxdeg, leaves, frac_le = [], [], [], [], []
    for _ in range(trials):
        total, weights, deg = kruskal(n, rng)
        totals.append(total)
        maxes.append(weights[-1])
        maxdeg.append(max(deg))
        leaves.append(sum(1 for d in deg if d == 1) / n)
        frac_le.append(sum(1 for w in weights if w <= 1.0 / n) / (n - 1))
    return {
        "n": n, "trials": trials,
        "mean_total": statistics.fmean(totals),
        "median_total": statistics.median(totals),
        "sd_total": statistics.pstdev(totals),
        "se_total": statistics.pstdev(totals) / math.sqrt(trials),
        "deficit": ZETA3 - statistics.fmean(totals),
        "mean_max": statistics.fmean(maxes),
        "median_max": statistics.median(maxes),
        "max_ratio_n_over_lnn": statistics.fmean(maxes) * n / math.log(n),
        "max_mean_over_median": statistics.fmean(maxes) / statistics.median(maxes),
        "mean_maxdeg": statistics.fmean(maxdeg),
        "mean_leaf_frac": statistics.fmean(leaves),
        "mean_frac_w_le_1_over_n": statistics.fmean(frac_le),
    }

def main():
    plan = [(25, 800), (50, 600), (100, 400), (200, 300), (400, 200), (800, 80)]
    rows = []
    for n, t in plan:
        r = trial_stats(n, t, seed=493000 + n)
        rows.append(r)
        print(json.dumps(r), flush=True)
    # deficit exponent from n>=50
    # deficit can cross zero within noise (observed 2026-12-30: negative at
    # n=400/800); fit only positive-deficit points and report the crossing.
    pos = [r for r in rows if r["n"] >= 50 and r["deficit"] > 0]
    xs = [math.log(r["n"]) for r in pos]
    ys = [math.log(r["deficit"]) for r in pos]
    if len(pos) >= 2:
        mx, my = statistics.fmean(xs), statistics.fmean(ys)
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    else:
        slope = 0.0
    by_n = {r["n"]: r for r in rows}
    print(json.dumps({
        "alpha_deficit_positive_points": -slope if len(pos) >= 2 else None,
        "positive_deficit_ns": [r["n"] for r in pos],
        "monotone_mean": all(rows[i]["mean_total"] < rows[i + 1]["mean_total"] for i in range(len(rows) - 1)),
        "sd_ratio_400_100": by_n[400]["sd_total"] / by_n[100]["sd_total"],
        "zeta3": ZETA3,
    }))

if __name__ == "__main__":
    main()
