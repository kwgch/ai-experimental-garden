#!/usr/bin/env python3
"""exp735: LPT scheduling typical ratio vs exact optimum (m=2).

Jobs are positive integers; exact OPT via subset-sum bitset.
Alternative mechanisms: random-order list scheduling, random assignment.
Robustness: exponential jobs.
"""
import random
import statistics


def opt_makespan2(jobs):
    bits = 1
    for x in jobs:
        bits |= bits << x
    total = sum(jobs)
    # largest achievable sum <= total//2
    half = total // 2
    masked = bits & ((1 << (half + 1)) - 1)
    s = masked.bit_length() - 1
    return total - s


def greedy_makespan(jobs_in_order, m=2):
    loads = [0] * m
    for x in jobs_in_order:
        i = loads.index(min(loads))
        loads[i] += x
    return max(loads)


def lpt_makespan(jobs, m=2):
    return greedy_makespan(sorted(jobs, reverse=True), m)


def run(reps=20000, n=20, seed=735):
    rng = random.Random(seed)
    out = {}
    for dist in ("uniform", "exponential"):
        ratios_lpt, ratios_list, ratios_rand, imbalances = [], [], [], []
        n_opt = 0
        for _ in range(reps):
            if dist == "uniform":
                jobs = [rng.randint(1, 1000) for _ in range(n)]
            else:
                jobs = [max(1, int(rng.expovariate(1 / 500))) for _ in range(n)]
            opt = opt_makespan2(jobs)
            lpt = lpt_makespan(jobs)
            order = jobs[:]
            rng.shuffle(order)
            lst = greedy_makespan(order)
            loads = [0, 0]
            for x in jobs:
                loads[rng.randrange(2)] += x
            rnd = max(loads)
            ratios_lpt.append(lpt / opt)
            ratios_list.append(lst / opt)
            ratios_rand.append(rnd / opt)
            imbalances.append(abs(sum(jobs) - 2 * opt))
            n_opt += lpt == opt
        out[dist] = {
            "imbalance_mean": statistics.mean(imbalances),
            "imbalance_median": statistics.median(imbalances),
            "lpt_mean": statistics.mean(ratios_lpt),
            "lpt_median": statistics.median(ratios_lpt),
            "lpt_se": statistics.pstdev(ratios_lpt) / reps ** 0.5,
            "lpt_p_opt": n_opt / reps,
            "lpt_p_gt102": sum(r > 1.02 for r in ratios_lpt) / reps,
            "lpt_max": max(ratios_lpt),
            "list_mean": statistics.mean(ratios_list),
            "list_median": statistics.median(ratios_list),
            "rand_mean": statistics.mean(ratios_rand),
            "rand_median": statistics.median(ratios_rand),
        }
        print(dist, {k: round(v, 6) for k, v in out[dist].items()}, flush=True)
    return out


if __name__ == "__main__":
    run()
