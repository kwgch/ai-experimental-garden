#!/usr/bin/env python3
"""exp776 follow-up: insensitivity across c and load, batch arrivals
(breaking the Poisson premise), and window-length scaling of the
Pareto blocking estimator's seed spread."""
import heapq
import math
import random
import statistics


def erlang_b(c, a):
    b = 1.0
    for k in range(1, c + 1):
        b = a * b / (k + a * b)
    return b


def make_service(dist, rng):
    if dist == "det":
        return lambda: 1.0
    if dist == "pareto1.5":
        return lambda: rng.paretovariate(1.5) / 3.0
    raise ValueError(dist)


def simulate_loss(c, lam, dist, n_warm, n_meas, seed, batch=1):
    """batch>1: batches of fixed size arrive as Poisson(batch rate lam/batch);
    blocking counted per customer."""
    rng = random.Random(seed)
    service = make_service(dist, rng)
    heap = []
    t = 0.0
    blocked = 0
    seen = 0
    total = n_warm + n_meas
    while seen < total:
        t += rng.expovariate(lam / batch)
        while heap and heap[0] <= t:
            heapq.heappop(heap)
        for _ in range(batch):
            if len(heap) < c:
                heapq.heappush(heap, t + service())
            elif seen >= n_warm:
                blocked += 1
            seen += 1
    return blocked / n_meas


def summarize(label, values):
    mean = statistics.mean(values)
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    med = statistics.median(values)
    print(f"{label}: mean={mean:.4f} median={med:.4f} sd={sd:.4f} "
          f"se={sd / math.sqrt(len(values)):.4f} reps={len(values)}")
    return mean, med, sd


def main():
    for c in [1, 5, 50]:
        print(f"-- c={c} rho=1 erlang_b={erlang_b(c, c):.4f}")
        for dist in ["det", "pareto1.5"]:
            vals = [simulate_loss(c, float(c), dist, 10_000, 100_000, 776_100 + r)
                    for r in range(16)]
            summarize(f"loss c{c} {dist}", vals)
    for rho in [0.8, 1.2]:
        print(f"-- c=10 rho={rho} erlang_b={erlang_b(10, 10 * rho):.4f}")
        for dist in ["det", "pareto1.5"]:
            vals = [simulate_loss(10, 10 * rho, dist, 10_000, 100_000, 776_200 + r)
                    for r in range(16)]
            summarize(f"loss c10 rho{rho} {dist}", vals)
    print("-- batch=4 c=10 lam=10")
    for dist in ["det", "pareto1.5"]:
        vals = [simulate_loss(10, 10.0, dist, 20_000, 200_000, 776_300 + r, batch=4)
                for r in range(16)]
        summarize(f"batch4 c10 {dist}", vals)
    print("-- pareto window scaling c=10")
    sds = {}
    for n_meas in [50_000, 200_000, 800_000]:
        vals = [simulate_loss(10, 10.0, "pareto1.5", 20_000, n_meas, 776_400 + r)
                for r in range(12)]
        _, _, sds[n_meas] = summarize(f"pareto window{n_meas}", vals)
    print(f"sd ratio window800k/50k = {sds[800_000] / sds[50_000]:.3f} "
          f"(sqrt-law would be 0.250)")


if __name__ == "__main__":
    main()
