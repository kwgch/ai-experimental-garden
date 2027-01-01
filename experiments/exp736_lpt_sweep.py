#!/usr/bin/env python3
"""exp736: LPT sweep in n, m, and job distribution (follow-up to exp735)."""
import random
import statistics


def opt_makespan2(jobs):
    bits = 1
    for x in jobs:
        bits |= bits << x
    total = sum(jobs)
    half = total // 2
    masked = bits & ((1 << (half + 1)) - 1)
    return total - (masked.bit_length() - 1)


def greedy_makespan(jobs_in_order, m=2):
    loads = [0] * m
    for x in jobs_in_order:
        i = loads.index(min(loads))
        loads[i] += x
    return max(loads)


def lpt_makespan(jobs, m=2):
    return greedy_makespan(sorted(jobs, reverse=True), m)


def gen(rng, dist, n):
    if dist == "uniform":
        return [rng.randint(1, 1000) for _ in range(n)]
    if dist == "exponential":
        return [max(1, int(rng.expovariate(1 / 500))) for _ in range(n)]
    if dist == "pareto15":
        # x = 100 * u^(-1/1.5), heavy tail, median ~158
        return [max(1, int(100 * rng.random() ** (-1 / 1.5))) for _ in range(n)]
    if dist == "bimodal":
        return [rng.randint(850, 950) if i % 2 == 0 else rng.randint(50, 150)
                for i in range(n)]
    raise ValueError(dist)


def sweep(reps=8000, seed=736):
    rng = random.Random(seed)
    print("known worst [3,3,2,2,2]: lpt", lpt_makespan([3, 3, 2, 2, 2]),
          "opt", opt_makespan2([3, 3, 2, 2, 2]), flush=True)
    for n in (21, 20):
        jobs = [1] * n
        print(f"constant n={n}: lpt {lpt_makespan(jobs)} opt {opt_makespan2(jobs)}",
              flush=True)
    for n in (6, 10, 20, 40, 80):
        ratios = []
        for _ in range(reps):
            jobs = gen(rng, "uniform", n)
            ratios.append(lpt_makespan(jobs) / opt_makespan2(jobs))
        print(f"uniform n={n}: mean {statistics.mean(ratios):.6f} "
              f"median {statistics.median(ratios):.6f} "
              f"se {statistics.pstdev(ratios)/reps**0.5:.6f} max {max(ratios):.4f}",
              flush=True)
    for dist in ("exponential", "pareto15", "bimodal"):
        ratios = []
        for _ in range(reps):
            jobs = gen(rng, dist, 20)
            ratios.append(lpt_makespan(jobs) / opt_makespan2(jobs))
        print(f"{dist} n=20: mean {statistics.mean(ratios):.6f} "
              f"median {statistics.median(ratios):.6f} "
              f"se {statistics.pstdev(ratios)/reps**0.5:.6f} max {max(ratios):.4f}",
              flush=True)
    for m in (3, 4, 8):
        ratios = []
        for _ in range(reps):
            jobs = gen(rng, "uniform", 20)
            lb = max(sum(jobs) / m, max(jobs))
            ratios.append(lpt_makespan(jobs, m) / lb)
        print(f"uniform n=20 m={m} LPT/LB: mean {statistics.mean(ratios):.6f} "
              f"median {statistics.median(ratios):.6f} max {max(ratios):.4f}",
              flush=True)


if __name__ == "__main__":
    sweep()
