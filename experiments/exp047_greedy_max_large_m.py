#!/usr/bin/env python3
"""Greedy largest-piece splitting: max*m at m=100/300/1000 (Uncertainty 52)."""
import heapq, random, statistics

def greedy_max(m, rng):
    heap = [-1.0]
    while len(heap) < m:
        x = -heapq.heappop(heap)
        u = rng.random()
        heapq.heappush(heap, -x * u)
        heapq.heappush(heap, -x * (1 - u))
    return -heap[0]

def run(m, trials=20000, seed=4701):
    rng = random.Random(seed)
    vals = [greedy_max(m, rng) * m for _ in range(trials)]
    mean = statistics.fmean(vals)
    sd = statistics.stdev(vals)
    svals = sorted(vals)
    return {"m": m, "trials": trials, "mean_max_m": mean, "sd_max_m": sd,
            "se": sd / trials ** 0.5, "median_max_m": svals[trials // 2],
            "p90_max_m": svals[int(trials * 0.9)]}

if __name__ == "__main__":
    import json
    for m, trials, seed in [(100, 20000, 4701), (300, 20000, 4702), (1000, 6000, 4703),
                            (100, 8000, 4791), (300, 8000, 4792)]:
        print(json.dumps(run(m, trials, seed)))
