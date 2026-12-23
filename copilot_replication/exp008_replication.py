#!/usr/bin/env python3
"""Independent replication of experiment 008, using only the standard library."""

import random


N = 401
TRIALS = 200
SEED = 20261226
PROBABILITIES = {
    4: (0.55, 0.60, 0.65, 0.70, 0.75, 0.80),
    6: (0.55, 0.60, 0.65),
}


def random_regular_graph(n, degree, rng):
    """Randomize a circulant graph using attempted double-edge swaps."""
    if degree < 0 or degree >= n or degree % 2:
        raise ValueError("degree must be even and smaller than n")
    neighbors = [set() for _ in range(n)]
    edges = []
    for node in range(n):
        for offset in range(1, degree // 2 + 1):
            other = (node + offset) % n
            neighbors[node].add(other)
            neighbors[other].add(node)
            edges.append((node, other))

    for _ in range(20 * len(edges)):
        first = rng.randrange(len(edges))
        second = rng.randrange(len(edges))
        if first == second:
            continue
        a, b = edges[first]
        c, d = edges[second]
        if rng.randrange(2):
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
        edges[first] = (a, c)
        edges[second] = (b, d)

    return tuple(tuple(sorted(adjacent)) for adjacent in neighbors)


def evolve(graph, initial):
    """Return all-A status, cycle-averaged A fraction, period and transient."""
    state = bytes(initial)
    seen = {}
    history = []
    while state not in seen:
        seen[state] = len(history)
        history.append(state)
        next_state = []
        for node, adjacent in enumerate(graph):
            votes = state[node] + sum(state[other] for other in adjacent)
            electorate = len(adjacent) + 1
            if 2 * votes == electorate:
                next_state.append(state[node])
            else:
                next_state.append(int(2 * votes > electorate))
        state = bytes(next_state)

    transient = seen[state]
    cycle = history[transient:]
    mean_fraction = sum(sum(item) for item in cycle) / (len(cycle) * len(graph))
    return all(state), mean_fraction, len(cycle), transient


def run():
    rng = random.Random(SEED)
    for degree, probabilities in PROBABILITIES.items():
        results = {p: [] for p in probabilities}
        for _ in range(TRIALS):
            graph = random_regular_graph(N, degree, rng)
            uniforms = [rng.random() for _ in range(N)]
            for p in probabilities:
                results[p].append(evolve(graph, (u < p for u in uniforms)))
        yield degree, results


def main():
    for degree, results in run():
        print(f"d={degree}")
        rates = []
        for p, outcomes in results.items():
            successes = sum(outcome[0] for outcome in outcomes)
            mean_fraction = sum(outcome[1] for outcome in outcomes) / len(outcomes)
            cycles = sum(outcome[2] > 1 for outcome in outcomes)
            max_period = max(outcome[2] for outcome in outcomes)
            max_transient = max(outcome[3] for outcome in outcomes)
            rates.append((p, successes / len(outcomes)))
            print(
                f"p={p:.2f} all-A={successes}/{len(outcomes)} "
                f"({successes / len(outcomes):.3f}) "
                f"mean-final-A={mean_fraction:.6f} "
                f"cycles={cycles} max-period={max_period} "
                f"max-transient={max_transient}"
            )
        if degree == 4:
            for (p0, r0), (p1, r1) in zip(rates, rates[1:]):
                if r0 <= 0.5 <= r1 and r1 != r0:
                    p50 = p0 + (0.5 - r0) * (p1 - p0) / (r1 - r0)
                    print(f"p50={p50:.6f}")
                    break
            else:
                print("p50=not bracketed")


if __name__ == "__main__":
    main()
