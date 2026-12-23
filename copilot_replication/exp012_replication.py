#!/usr/bin/env python3
"""Independent replication of experiment 012 using only the standard library."""

import random


SEED = 20261230
SIZES = ((101, 300), (401, 200), (1601, 80))
LEVELS = tuple(i / 40 for i in range(25, 33))


def random_regular_graph(n, rng):
    """Sample a uniform simple 4-regular graph by rejecting invalid pairings."""
    stubs = [vertex for vertex in range(n) for _ in range(4)]
    while True:
        rng.shuffle(stubs)
        neighbors = [[] for _ in range(n)]
        for i in range(0, len(stubs), 2):
            a, b = stubs[i], stubs[i + 1]
            if a == b or b in neighbors[a]:
                break
            neighbors[a].append(b)
            neighbors[b].append(a)
        else:
            return neighbors


def neighborhood_masks(neighbors):
    return [sum(1 << v for v in [u, *adj]) for u, adj in enumerate(neighbors)]


def reaches_all_a(initial, masks):
    """Run synchronous majority until all A or a previously seen state."""
    full = (1 << len(masks)) - 1
    state = initial
    seen = set()
    while state != full and state not in seen:
        seen.add(state)
        state = sum(
            1 << vertex
            for vertex, mask in enumerate(masks)
            if (state & mask).bit_count() >= 3
        )
    return state == full


def first_success(initial_states, masks):
    """Find the first all-A outcome in nested initial states."""
    low, high = 0, len(initial_states)
    while low < high:
        middle = (low + high) // 2
        if reaches_all_a(initial_states[middle], masks):
            high = middle
        else:
            low = middle + 1
    return low


def crossing(levels, rates, target):
    """Interpolate the first crossing; return None if it is not bracketed."""
    if rates[0] == target:
        return levels[0]
    for i in range(1, len(levels)):
        if rates[i - 1] <= target <= rates[i] and rates[i] > rates[i - 1]:
            return levels[i - 1] + (levels[i] - levels[i - 1]) * (
                (target - rates[i - 1]) / (rates[i] - rates[i - 1])
            )
    return None


def run_size(n, trials, rng):
    successes = [[0] * len(LEVELS) for _ in range(2)]
    for _ in range(trials):
        masks = neighborhood_masks(random_regular_graph(n, rng))
        uniforms = [rng.random() for _ in range(n)]
        order = sorted(range(n), key=uniforms.__getitem__)
        iid = [
            sum(1 << v for v, value in enumerate(uniforms) if value < level)
            for level in LEVELS
        ]
        fixed = [
            sum(1 << v for v in order[:round(level * n)]) for level in LEVELS
        ]
        for counts, states in zip(successes, (iid, fixed)):
            first = first_success(states, masks)
            for i in range(first, len(LEVELS)):
                counts[i] += 1
    return successes


def main():
    rng = random.Random(SEED)
    print(f"seed={SEED}", flush=True)
    for n, trials in SIZES:
        successes = run_size(n, trials, rng)
        print(f"\nn={n}, trials={trials}", flush=True)
        for label, counts in zip(("iid", "fixed"), successes):
            rates = [count / trials for count in counts]
            q25, q50, q75 = (crossing(LEVELS, rates, q) for q in (0.25, 0.5, 0.75))
            width = None if q25 is None or q75 is None else q75 - q25
            print(f"{label}: counts={counts}", flush=True)
            print(f"  p25={q25}, p50={q50}, p75={q75}, width={width}", flush=True)


if __name__ == "__main__":
    main()
