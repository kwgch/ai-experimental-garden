#!/usr/bin/env python3
"""exp524: Bak-Sneppen avalanches and localisation of activity.

Avalanche = maximal run of steps with min fitness < f0.
Jump distance = circular distance between successive argmin sites.
"""
import heapq
import random
import statistics


def avalanche_sizes(mins, f0):
    sizes, cur = [], 0
    for f in mins:
        if f < f0:
            cur += 1
        elif cur:
            sizes.append(cur)
            cur = 0
    if cur:
        sizes.append(cur)
    return sizes


def run(n, burn, measure, seed):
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
        replace(i)
        replace((i - 1) % n)
        replace((i + 1) % n)
        return f, i

    for _ in range(burn):
        step()
    mins, pos = [], []
    for _ in range(measure):
        f, i = step()
        mins.append(f)
        pos.append(i)
    return mins, pos


def main():
    n, burn, measure, seeds = 2000, 200000, 400000, 8
    all_mins, jumps = [], []
    per_seed = []
    for s in range(seeds):
        mins, pos = run(n, burn, measure, 2000 + s)
        all_mins.append(mins)
        jumps += [min(abs(b - a), n - abs(b - a))
                  for a, b in zip(pos, pos[1:])]
        per_seed.append(statistics.fmean(mins))
        print(f"seed={s} min_mean={per_seed[-1]:.4f} "
              f"frac_min_lt_0.6={sum(1 for f in mins if f < 0.6)/len(mins):.4f}")
    print(f"N={n} seeds={seeds} min_mean={statistics.fmean(per_seed):.4f} "
          f"SE={statistics.stdev(per_seed)/seeds**0.5:.4f}")
    for f0 in (0.5, 0.6, 0.65):
        sizes = []
        for mins in all_mins:
            sizes += avalanche_sizes(mins, f0)
        sizes_sorted = sorted(sizes)
        p90 = sizes_sorted[int(0.9 * len(sizes_sorted))]
        print(f"f0={f0} avalanches={len(sizes)} mean={statistics.fmean(sizes):.2f} "
              f"median={statistics.median(sizes)} p90={p90} max={max(sizes)} "
              f"frac_size1={sum(1 for x in sizes if x == 1)/len(sizes):.4f} "
              f"P_ge_100={sum(1 for x in sizes if x >= 100)/len(sizes):.5f} "
              f"P_ge_1000={sum(1 for x in sizes if x >= 1000)/len(sizes):.5f}")
    jumps_sorted = sorted(jumps)
    print(f"jumps={len(jumps)} median={statistics.median(jumps)} "
          f"mean={statistics.fmean(jumps):.2f} "
          f"p90={jumps_sorted[int(0.9*len(jumps_sorted))]} "
          f"frac_le_2={sum(1 for d in jumps if d <= 2)/len(jumps):.4f} "
          f"frac_le_10={sum(1 for d in jumps if d <= 10)/len(jumps):.4f} "
          f"frac_gt_100={sum(1 for d in jumps if d > 100)/len(jumps):.4f}")


if __name__ == "__main__":
    main()
