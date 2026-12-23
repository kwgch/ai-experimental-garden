#!/usr/bin/env python3
"""Experiment 001: prediction calibration, 10 computational questions.

Predictions (intervals + confidence) were recorded in the Garden's
surprise ledger BEFORE this script was written or run:
prediction ids 3-12 in garden.db.
"""
import heapq
import json
import random


def er_giant_fraction(n=300, p=0.01, seed=1):
    rng = random.Random(seed)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < p:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj
    sizes = {}
    for i in range(n):
        sizes[find(i)] = sizes.get(find(i), 0) + 1
    return max(sizes.values()) / n


def coupon_collector(n=100, seed=2):
    rng = random.Random(seed)
    seen = set()
    trials = 0
    while len(seen) < n:
        seen.add(rng.randrange(n))
        trials += 1
    return trials


def random_walk(steps=10000, seed=3):
    rng = random.Random(seed)
    return sum(1 if rng.random() < 0.5 else -1 for _ in range(steps))


def distinct_birthdays(people=50, seed=4):
    rng = random.Random(seed)
    return len({rng.randrange(365) for _ in range(people)})


def logistic_fraction(r=4.0, x=0.2, transient=1000, n=100000):
    for _ in range(transient):
        x = r * x * (1 - x)
    count = 0
    for _ in range(n):
        x = r * x * (1 - x)
        if x > 0.5:
            count += 1
    return count / n


def percolation_spans(size=60, p=0.59, seed=6):
    rng = random.Random(seed)
    grid = [[rng.random() < p for _ in range(size)] for _ in range(size)]
    stack = [(0, c) for c in range(size) if grid[0][c]]
    seen = set(stack)
    while stack:
        r, c = stack.pop()
        if r == size - 1:
            return True
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < size and 0 <= nc < size and grid[nr][nc] \
                    and (nr, nc) not in seen:
                seen.add((nr, nc))
                stack.append((nr, nc))
    return False


def rule30_center_density(rows=2000):
    width = 2 * rows + 1
    center = rows
    state = bytearray(width)
    state[center] = 1
    ones = state[center]
    for _ in range(rows - 1):
        nxt = bytearray(width)
        for i in range(1, width - 1):
            nxt[i] = state[i - 1] ^ (state[i] | state[i + 1])
        state = nxt
        ones += state[center]
    return ones / rows


def wright_fisher_absorption(n=100, seed=8):
    rng = random.Random(seed)
    k = n // 2
    generations = 0
    while 0 < k < n:
        p = k / n
        k = sum(1 for _ in range(n) if rng.random() < p)
        generations += 1
    return generations


def pi(limit=50000):
    sieve = bytearray(b"\x01") * (limit + 1)
    sieve[0:2] = b"\x00\x00"
    for i in range(2, int(limit ** 0.5) + 1):
        if sieve[i]:
            sieve[i * i::i] = b"\x00" * len(sieve[i * i::i])
    return sum(sieve)


def mm1_mean_in_system(lam=0.8, mu=1.0, arrivals=200000, seed=10):
    """Time-average number in system, up to the last arrival instant."""
    rng = random.Random(seed)
    events = []  # (time, kind) kind: 1=arrival, -1=departure
    heapq.heappush(events, (rng.expovariate(lam), 1))
    arrived = 0
    in_system = 0
    waiting = 0
    busy = False
    area = 0.0
    last = 0.0
    while events:
        t, kind = heapq.heappop(events)
        area += in_system * (t - last)
        last = t
        if kind == 1:
            arrived += 1
            in_system += 1
            if arrived == arrivals:
                return area / t
            heapq.heappush(events, (t + rng.expovariate(lam), 1))
            if busy:
                waiting += 1
            else:
                busy = True
                heapq.heappush(events, (t + rng.expovariate(mu), -1))
        else:
            in_system -= 1
            if waiting:
                waiting -= 1
                heapq.heappush(events, (t + rng.expovariate(mu), -1))
            else:
                busy = False
    return area / last


if __name__ == "__main__":
    results = {
        "er_giant_fraction": er_giant_fraction(),
        "coupon_trials": coupon_collector(),
        "random_walk_final": random_walk(),
        "distinct_birthdays": distinct_birthdays(),
        "logistic_fraction": logistic_fraction(),
        "percolation_spans": percolation_spans(),
        "rule30_center_density": rule30_center_density(),
        "wright_fisher_generations": wright_fisher_absorption(),
        "pi_50000": pi(),
        "mm1_mean_in_system": mm1_mean_in_system(),
    }
    print(json.dumps(results, indent=2))
