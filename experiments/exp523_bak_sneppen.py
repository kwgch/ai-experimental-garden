#!/usr/bin/env python3
"""exp523: Bak-Sneppen extremal evolution -- is the threshold made by locality?

Spatial (min + 2 neighbours replaced) vs random-neighbour alternative
(min + 2 random sites) vs K=4 robustness (min + 2 each side).
Flux balance: 3*fc = 1 + 2r, r = P(companion below fc | selected).
Spatial fc~0.667 => r~0.5; random neighbours r~0 => fc~1/3.
"""
import heapq
import random
import statistics


def run(n, burn, measure, seed, mode):
    rng = random.Random(seed)
    fit = [rng.random() for _ in range(n)]
    ver = [0] * n
    heap = [(fit[i], i, 0) for i in range(n)]
    heapq.heapify(heap)

    def replace(i):
        fit[i] = rng.random()
        ver[i] += 1
        heapq.heappush(heap, (fit[i], i, ver[i]))

    def step():
        while True:
            f, i, v = heapq.heappop(heap)
            if v == ver[i]:
                break
        if mode == "spatial2":
            comp = [(i - 1) % n, (i + 1) % n]
        elif mode == "spatial4":
            comp = [(i - 2) % n, (i - 1) % n, (i + 1) % n, (i + 2) % n]
        elif mode == "random2":
            comp = []
            while len(comp) < 2:
                j = rng.randrange(n)
                if j != i and j not in comp:
                    comp.append(j)
        else:
            raise ValueError(mode)
        below = sum(1 for j in comp if fit[j] < 0.66702)
        replace(i)
        for j in comp:
            replace(j)
        return f, i, below, len(comp)

    for _ in range(burn):
        step()
    min_sum = 0.0
    comp_below = 0
    comp_tot = 0
    snaps = []
    for t in range(measure):
        f, i, below, k = step()
        min_sum += f
        comp_below += below
        comp_tot += k
        if (t + 1) % 10000 == 0:
            snaps.append(list(fit))
    flat = [x for s in snaps for x in s]
    return {
        "mean_fit": statistics.fmean(flat),
        "median_fit": statistics.median(flat),
        "frac_lt_0.6": sum(1 for x in flat if x < 0.6) / len(flat),
        "frac_lt_fc": sum(1 for x in flat if x < 0.66702) / len(flat),
        "frac_gt_0.9": sum(1 for x in flat if x > 0.9) / len(flat),
        "min_mean": min_sum / measure,
        "comp_below_rate": comp_below / comp_tot,
        "fit": fit,
    }


def main():
    n, burn, measure, seeds = 1000, 100000, 50000, 12
    for mode in ("spatial2", "random2", "spatial4"):
        rows = [run(n, burn, measure, 1000 + s, mode) for s in range(seeds)]
        print(f"mode={mode} N={n} seeds={seeds} burn={burn} measure={measure}")
        for key in ("mean_fit", "median_fit", "frac_lt_0.6", "frac_lt_fc",
                    "frac_gt_0.9", "min_mean", "comp_below_rate"):
            vals = [r[key] for r in rows]
            se = statistics.stdev(vals) / seeds ** 0.5
            print(f"  {key}={statistics.fmean(vals):.4f} SE={se:.4f} "
                  f"seed_range=[{min(vals):.4f},{max(vals):.4f}]")


if __name__ == "__main__":
    main()
