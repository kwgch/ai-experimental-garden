"""exp210 follow-up (Uncertainty209): BA max-degree coefficient at n=200000.
Centre check: n nodes, ~m*n edges; max degree is an extreme, summarised by
median across seeds with mean alongside. argmax birth index by median/rate.
Alternative mechanism: coefficient grows like log n (ratio > sqrt(10)).
Robustness: single-edge initial condition instead of (m+1)-clique seed.
"""
import random
import sys
import numpy as np


def ba_degrees(n, m, rng, single_edge_start=False):
    deg = [0] * n
    if single_edge_start:
        deg[0] = deg[1] = 1
        stubs = [0, 1]
        start = 2
    else:
        seed = m + 1
        for i in range(seed):
            deg[i] = seed - 1
        stubs = []
        for i in range(seed):
            stubs.extend([i] * (seed - 1))
        start = seed
    rand = rng.random
    for v in range(start, n):
        targets = set()
        mm = min(m, v)
        while len(targets) < mm:
            t = stubs[int(rand() * len(stubs))]
            if t != v:
                targets.add(t)
        for t in targets:
            deg[t] += 1
            stubs.append(t)
            stubs.append(v)
        deg[v] = mm
    return np.asarray(deg)


def run(n, m, seeds, seed0, single_edge_start=False, label=""):
    maxs, argmaxs, second_ratio = [], [], []
    for s in range(seeds):
        deg = ba_degrees(n, m, random.Random(seed0 + s), single_edge_start)
        top2 = np.partition(deg, -2)[-2:]
        maxs.append(int(deg.max()))
        argmaxs.append(int(deg.argmax()))
        second_ratio.append(float(top2.min() / top2.max()))
    maxs = np.asarray(maxs, dtype=float)
    coeff = maxs / np.sqrt(n)
    print(f"{label} m={m} n={n} seeds={seeds}: max_med={np.median(maxs):.0f} "
          f"max_mean={maxs.mean():.1f} coeff_med={np.median(coeff):.3f} "
          f"coeff_mean={coeff.mean():.3f} P(coeff>4)={np.mean(coeff>4):.3f} "
          f"argmax_med={np.median(argmaxs):.0f} P(argmax<100)={np.mean(np.asarray(argmaxs)<100):.3f} "
          f"second_ratio_med={np.median(second_ratio):.3f}", flush=True)
    return float(np.median(maxs))


def main():
    scale = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    n_big, n_small = 200000 // scale, 20000 // scale
    s2 = max(4, 32 // scale)
    med_big = run(n_big, 2, s2, 210000, label="BA")
    med_small = run(n_small, 2, s2, 211000, label="BA")
    print(f"RATIO max_med {n_big}/{n_small} = {med_big/med_small:.3f}", flush=True)
    run(n_big, 1, max(4, 16 // scale), 212000, label="BA")
    run(n_big, 3, max(4, 16 // scale), 213000, label="BA")
    run(n_big, 2, max(4, 16 // scale), 214000, single_edge_start=True,
        label="BA single-edge-start")


if __name__ == "__main__":
    main()
