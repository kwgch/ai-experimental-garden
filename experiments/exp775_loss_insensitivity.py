#!/usr/bin/env python3
"""exp775: transfer F x B - Erlang loss system insensitivity.

M/G/c/c blocking: does the service-time tail (motif B, which splits
M/G/1 mean wait 17x in exp609) move blocking, or does universality
(motif F) hold - only the mean matters?  Also: estimator spread across
seeds, and the M/G/1 queue as alternative mechanism.
"""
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
    if dist == "exp":
        return lambda: rng.expovariate(1.0)
    if dist == "lognorm2":
        return lambda: math.exp(rng.gauss(-2.0, 2.0))  # mean 1, median e^-2
    if dist == "pareto1.5":
        # xm=1/3, alpha=1.5 -> mean 1, infinite variance
        return lambda: rng.paretovariate(1.5) / 3.0
    raise ValueError(dist)


def simulate_loss(c, lam, dist, n_warm, n_meas, seed):
    rng = random.Random(seed)
    service = make_service(dist, rng)
    heap = []  # departure times of busy servers (<= c entries)
    t = 0.0
    blocked = 0
    for i in range(n_warm + n_meas):
        t += rng.expovariate(lam)
        while heap and heap[0] <= t:
            heapq.heappop(heap)
        if len(heap) < c:
            heapq.heappush(heap, t + service())
        elif i >= n_warm:
            blocked += 1
    return blocked / n_meas


def simulate_mg1_mean_wait(rho, dist, n, seed):
    """Lindley recursion, mean service 1, arrival rate rho."""
    rng = random.Random(seed)
    service = make_service(dist, rng)
    wait = 0.0
    total = 0.0
    warm = n // 10
    for i in range(n):
        if i >= warm:
            total += wait
        wait = max(0.0, wait + service() - rng.expovariate(rho))
    return total / (n - warm)


def summarize(label, values):
    mean = statistics.mean(values)
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    med = statistics.median(values)
    print(f"{label}: mean={mean:.4f} median={med:.4f} sd={sd:.4f} "
          f"se={sd / math.sqrt(len(values)):.4f} reps={len(values)}")
    return mean, med, sd


def main():
    print(f"erlang_b(10,10)={erlang_b(10, 10):.4f} erlang_b(20,20)={erlang_b(20, 20):.4f}")
    means = {}
    sds = {}
    for dist in ["det", "exp", "lognorm2", "pareto1.5"]:
        vals = [simulate_loss(10, 10.0, dist, 20_000, 200_000, 775_000 + r)
                for r in range(24)]
        means[dist], _, sds[dist] = summarize(f"loss c10 {dist}", vals)
    print(f"spread max-min mean blocking = {max(means.values()) - min(means.values()):.4f}")
    print(f"sd ratio pareto/det = {sds['pareto1.5'] / sds['det']:.2f}")
    for dist in ["det", "pareto1.5"]:
        vals = [simulate_loss(20, 20.0, dist, 20_000, 200_000, 776_000 + r)
                for r in range(16)]
        summarize(f"loss c20 {dist}", vals)
    waits = {}
    for dist in ["det", "pareto1.5"]:
        vals = [simulate_mg1_mean_wait(0.9, dist, 200_000, 777_000 + r)
                for r in range(8)]
        waits[dist], _, _ = summarize(f"mg1 rho0.9 wait {dist}", vals)
    print(f"mg1 wait ratio pareto/det = {waits['pareto1.5'] / waits['det']:.2f}")


if __name__ == "__main__":
    main()
