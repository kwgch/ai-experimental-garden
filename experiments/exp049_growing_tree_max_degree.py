"""Exp049: max degree scaling in growing trees.

RRT: new node attaches uniformly to existing nodes (max children).
PA: attaches with prob proportional to degree (stub list), max degree.
PA A=1: prob proportional to degree+1 (stub list with one extra stub/node).
"""
import math
import random
import statistics

SIZES = [1000, 8000, 64000]
TRIALS = 300
SEED = 20261224


def rrt(n, rng):
    children = [0] * n
    for new in range(1, n):
        parent = rng.randrange(new)
        children[parent] += 1
    mx = max(children)
    return mx, children[0] == mx, children[0]


def pa(n, rng, attractiveness=0):
    # nodes 0-1 joined; stubs: degree (+A) copies of each node
    degree = [0] * n
    degree[0] = degree[1] = 1
    stubs = [0, 1] + ([0, 1] if attractiveness else [])
    for new in range(2, n):
        parent = stubs[rng.randrange(len(stubs))]
        degree[parent] += 1
        degree[new] = 1
        stubs.append(parent)
        stubs.append(new)
        if attractiveness:
            stubs.append(new)  # the +1 attractiveness stub, once per node
    mx = max(degree)
    return mx, (degree[0] == mx or degree[1] == mx), max(degree[0], degree[1])


def summarize(name, fn, rng):
    means = {}
    for n in SIZES:
        vals, oldest, rootvals = [], [], []
        for _ in range(TRIALS):
            mx, is_oldest, rootv = fn(n, rng)
            vals.append(mx); oldest.append(is_oldest); rootvals.append(rootv)
        m = statistics.mean(vals)
        se = statistics.pstdev(vals) / math.sqrt(TRIALS)
        means[n] = m
        print(f"{name} n={n} mean_max={m:.3f} se={se:.3f} sd={statistics.pstdev(vals):.3f} "
              f"oldest_is_max={statistics.mean(oldest):.3f} mean_oldest={statistics.mean(rootvals):.3f}")
    slope = math.log(means[SIZES[-1]] / means[SIZES[0]]) / math.log(SIZES[-1] / SIZES[0])
    slope_mid = math.log(means[SIZES[-1]] / means[SIZES[1]]) / math.log(SIZES[-1] / SIZES[1])
    print(f"{name} slope_1k_64k={slope:.4f} slope_8k_64k={slope_mid:.4f} "
          f"max_over_sqrt_n_64k={means[64000]/math.sqrt(64000):.3f}")
    return means


def main():
    rng = random.Random(SEED)
    summarize("RRT", rrt, rng)
    summarize("PA", lambda n, r: pa(n, r, 0), rng)
    summarize("PA_A1", lambda n, r: pa(n, r, 1), rng)
    # robustness: second seed, largest size only, RRT + PA
    rng2 = random.Random(SEED + 1)
    for name, fn in [("RRT", rrt), ("PA", lambda n, r: pa(n, r, 0))]:
        vals = [fn(64000, rng2)[0] for _ in range(150)]
        print(f"robust {name} n=64000 seed2 mean_max={statistics.mean(vals):.3f} "
              f"se={statistics.pstdev(vals)/math.sqrt(len(vals)):.3f}")


if __name__ == "__main__":
    main()
