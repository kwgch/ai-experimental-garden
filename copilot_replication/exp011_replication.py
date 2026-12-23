#!/usr/bin/env python3
"""Independent replication of synchronous majority on random 4-regular graphs."""

import random
import sys


SEED = 20261229
SIZES = ((101, 300), (401, 200), (1601, 100))
GRID = tuple(i / 40 for i in range(20, 41))
SWAPS_PER_EDGE = 10


def random_regular_graph(n, rng, swaps_per_edge=SWAPS_PER_EDGE):
    """Mix a 4-regular ring using accepted simple-graph double-edge swaps."""
    if n < 5:
        raise ValueError("a simple 4-regular graph needs at least 5 vertices")
    edges = [(i, (i + d) % n) for i in range(n) for d in (1, 2)]
    neighbors = [set() for _ in range(n)]
    for a, b in edges:
        neighbors[a].add(b)
        neighbors[b].add(a)
    if n == 5:
        return neighbors
    m = len(edges)
    accepted = 0
    while accepted < swaps_per_edge * m:
        i = rng.randrange(m)
        j = rng.randrange(m - 1)
        if j >= i:
            j += 1
        a, b = edges[i]
        c, d = edges[j]
        if rng.getrandbits(1):
            c, d = d, c
        if len({a, b, c, d}) != 4 or c in neighbors[a] or d in neighbors[b]:
            continue
        neighbors[a].remove(b)
        neighbors[b].remove(a)
        neighbors[c].remove(d)
        neighbors[d].remove(c)
        neighbors[a].add(c)
        neighbors[c].add(a)
        neighbors[b].add(d)
        neighbors[d].add(b)
        edges[i] = (a, c)
        edges[j] = (b, d)
        accepted += 1
    return neighbors


def neighborhood_masks(neighbors):
    return [sum(1 << j for j in adjacent | {i})
            for i, adjacent in enumerate(neighbors)]


def reaches_all_a(masks, uniforms, p):
    state = sum(1 << i for i, u in enumerate(uniforms) if u < p)
    all_a = (1 << len(masks)) - 1
    seen = set()
    while state not in seen:
        if state == all_a:
            return True
        seen.add(state)
        state = sum(1 << i for i, mask in enumerate(masks)
                    if (state & mask).bit_count() >= 3)
    return False


def first_success(masks, uniforms, grid):
    """Find the first successful grid point using monotonicity of majority."""
    low, high = 0, len(grid)
    while low < high:
        mid = (low + high) // 2
        if reaches_all_a(masks, uniforms, grid[mid]):
            high = mid
        else:
            low = mid + 1
    return low


def interpolate_p50(grid, counts, trials):
    for i, count in enumerate(counts):
        if 2 * count >= trials:
            if i == 0:
                raise ValueError("p50 is not bracketed by the grid")
            previous = counts[i - 1]
            return grid[i - 1] + (grid[i] - grid[i - 1]) * (
                trials / 2 - previous
            ) / (count - previous)
    raise ValueError("p50 is not bracketed by the grid")


def run_experiment(n, trials, rng, grid=GRID):
    thresholds = [0] * (len(grid) + 1)
    for trial in range(trials):
        masks = neighborhood_masks(random_regular_graph(n, rng))
        uniforms = [rng.random() for _ in range(n)]
        thresholds[first_success(masks, uniforms, grid)] += 1
        if (trial + 1) % 25 == 0 or trial + 1 == trials:
            print(f"n={n}: {trial + 1}/{trials}", file=sys.stderr, flush=True)
    counts = []
    total = 0
    for threshold in thresholds[:-1]:
        total += threshold
        counts.append(total)
    return counts


def main():
    rng = random.Random(SEED)
    print(f"seed={SEED}; accepted swaps per edge={SWAPS_PER_EDGE}", flush=True)
    for n, trials in SIZES:
        counts = run_experiment(n, trials, rng)
        print(f"\nn={n}, trials={trials}", flush=True)
        print(f"p50={interpolate_p50(GRID, counts, trials):.8f}", flush=True)
        for p, count in zip(GRID, counts):
            print(f"{p:.3f} {count}/{trials} {count / trials:.6f}", flush=True)


if __name__ == "__main__":
    main()
