"""exp494 follow-up: MST scaled edge-weight density, Exp-weight universality,
and Kruskal component rate at c=2 (n=400)."""
import json, math, random, statistics
from exp493_transfer_dg_mst import kruskal

def components_at(n, rng, c):
    """Component count after Kruskal/ER edges with w <= c/n (uniform weights)."""
    parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    comps = n
    thresh = c / n
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() <= thresh:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj
                    comps -= 1
    return comps / n

def main():
    n, trials = 400, 200
    rng = random.Random(494001)
    uni_totals, bins = [], [0] * 5
    edges_total = 0
    bounds = [0.5, 1.0, 2.0, 4.0, 8.0]
    for _ in range(trials):
        total, weights, _ = kruskal(n, rng, "uniform")
        uni_totals.append(total)
        for w in weights:
            c = n * w
            edges_total += 1
            for k, b in enumerate(bounds):
                if c < b:
                    bins[k] += 1
                    break
            else:
                bins[4] += 0  # >=8 counted below via remainder
    # bins[k] currently counts c < bounds[k] cumulatively per first match;
    # recompute properly: first-match means bins are [0,.5),[.5,1),[1,2),[2,4),[4,8)
    frac = [b / edges_total for b in bins]
    frac_ge8 = 1.0 - sum(frac)
    rng2 = random.Random(494002)
    exp_totals = [kruskal(n, rng2, "exp")[0] for _ in range(trials)]
    rng3 = random.Random(494003)
    comp_rates = [components_at(n, rng3, 2.0) for _ in range(120)]
    print(json.dumps({
        "n": n, "trials": trials,
        "uniform_mean": statistics.fmean(uni_totals),
        "uniform_median": statistics.median(uni_totals),
        "uniform_mean_over_median": statistics.fmean(uni_totals) / statistics.median(uni_totals),
        "uniform_sd": statistics.pstdev(uni_totals),
        "exp_mean": statistics.fmean(exp_totals),
        "exp_sd": statistics.pstdev(exp_totals),
        "exp_minus_uniform": statistics.fmean(exp_totals) - statistics.fmean(uni_totals),
        "se_diff": math.sqrt(statistics.pstdev(uni_totals) ** 2 + statistics.pstdev(exp_totals) ** 2) / math.sqrt(trials),
        "bin_frac_[0,.5)_[.5,1)_[1,2)_[2,4)_[4,8)": frac,
        "bin_frac_ge8": frac_ge8,
        "component_rate_c2": statistics.fmean(comp_rates),
        "component_rate_c2_sd": statistics.pstdev(comp_rates),
    }))

if __name__ == "__main__":
    main()
