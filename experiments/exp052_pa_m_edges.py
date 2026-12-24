#!/usr/bin/env python3
"""BA preferential attachment: max-degree coefficient vs edges-per-node m
(Uncertainty 57). Repeated-endpoint list gives exact degree-proportional choice."""
import json, random, statistics

def ba_max(n, m, rng):
    # start: clique of m+1 nodes (degree m each); endpoints list holds each
    # node degree-many times. New node attaches m distinct targets.
    deg = [m] * (m + 1)
    endpoints = [i for i in range(m + 1) for _ in range(m)]
    for new in range(m + 1, n):
        targets = set()
        while len(targets) < m:
            targets.add(endpoints[rng.randrange(len(endpoints))])
        deg.append(m)
        for t in targets:
            deg[t] += 1
            endpoints.append(t)
            endpoints.append(new)
    return max(deg)

def run(n, m, trials=200, seed=5201):
    rng = random.Random(seed)
    coeffs = [ba_max(n, m, rng) / n ** 0.5 for _ in range(trials)]
    mean = statistics.fmean(coeffs)
    sd = statistics.stdev(coeffs)
    return {"n": n, "m": m, "trials": trials, "mean_coeff": mean,
            "sd_coeff": sd, "se": sd / trials ** 0.5,
            "median_coeff": statistics.median(coeffs)}

if __name__ == "__main__":
    for n, m, trials, seed in [(64000, 1, 200, 5201), (64000, 2, 200, 5202),
                               (64000, 4, 200, 5203), (8000, 2, 400, 5204),
                               (64000, 2, 100, 5292)]:
        print(json.dumps(run(n, m, trials, seed)))
