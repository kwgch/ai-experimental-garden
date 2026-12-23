#!/usr/bin/env python3
"""Experiment 006: prediction calibration batch 2.

Eight questions from different domains. Predictions (intervals,
confidence, derivations, discard_if_wrong) were recorded in the
Garden's surprise ledger BEFORE this script was written or run:
prediction ids 29-37 in garden.db (29-36 = Q1-Q8, 37 = aggregate).
"""
import json
import random


def permutation_cycles(n=1000, seed=101):
    rng = random.Random(seed)
    perm = list(range(n))
    rng.shuffle(perm)
    seen = [False] * n
    cycles = 0
    for i in range(n):
        if not seen[i]:
            cycles += 1
            j = i
            while not seen[j]:
                seen[j] = True
                j = perm[j]
    return cycles


def empty_bins(balls=1000, bins=1000, seed=102):
    rng = random.Random(seed)
    occupied = [False] * bins
    for _ in range(balls):
        occupied[rng.randrange(bins)] = True
    return occupied.count(False)


def positive_occupation(steps=10000, seed=103):
    rng = random.Random(seed)
    pos = 0
    positive = 0
    for _ in range(steps):
        pos += 1 if rng.random() < 0.5 else -1
        if pos > 0:
            positive += 1
    return positive / steps


def absorption_time(start=50, upper=100, seed=104):
    rng = random.Random(seed)
    pos = start
    steps = 0
    while 0 < pos < upper:
        pos += 1 if rng.random() < 0.5 else -1
        steps += 1
    return steps


def quicksort_comparisons(n=1000, seed=105):
    rng = random.Random(seed)
    arr = list(range(n))
    rng.shuffle(arr)
    comparisons = 0
    stack = [(0, n)]
    while stack:
        lo, hi = stack.pop()
        if hi - lo <= 1:
            continue
        pivot = arr[lo]
        comparisons += hi - lo - 1
        lt = [x for x in arr[lo + 1:hi] if x < pivot]
        gt = [x for x in arr[lo + 1:hi] if x > pivot]
        arr[lo:hi] = lt + [pivot] + gt
        stack.append((lo, lo + len(lt)))
        stack.append((lo + len(lt) + 1, hi))
    return comparisons


def bst_height(n=1000, seed=106):
    rng = random.Random(seed)
    keys = list(range(n))
    rng.shuffle(keys)
    # Iterative insertion; node = [key, left_index, right_index, depth]
    nodes = [[keys[0], -1, -1, 1]]
    height = 1
    for key in keys[1:]:
        i = 0
        while True:
            side = 1 if key < nodes[i][0] else 2
            if nodes[i][side] == -1:
                nodes.append([key, -1, -1, nodes[i][3] + 1])
                nodes[i][side] = len(nodes) - 1
                height = max(height, nodes[-1][3])
                break
            i = nodes[i][side]
    return height


def sir_final_fraction(n=1000, initial_i=10, beta=2.0, gamma=1.0, seed=107):
    """Continuous-time SIR via Gillespie; beta is per S-I pair times n."""
    rng = random.Random(seed)
    s = n - initial_i
    i = initial_i
    ever = initial_i
    while i > 0:
        infection_rate = beta * s * i / n
        recovery_rate = gamma * i
        if rng.random() < infection_rate / (infection_rate + recovery_rate):
            s -= 1
            i += 1
            ever += 1
        else:
            i -= 1
    return ever / n


def pattern_waiting(pattern=(1, 1, 0), seed=108):
    rng = random.Random(seed)
    window = []
    flips = 0
    while True:
        window.append(1 if rng.random() < 0.5 else 0)
        flips += 1
        if len(window) > len(pattern):
            window.pop(0)
        if tuple(window) == pattern:
            return flips


if __name__ == "__main__":
    results = {
        "q1_permutation_cycles": permutation_cycles(),
        "q2_empty_bins": empty_bins(),
        "q3_positive_occupation": positive_occupation(),
        "q4_absorption_time": absorption_time(),
        "q5_quicksort_comparisons": quicksort_comparisons(),
        "q6_bst_height": bst_height(),
        "q7_sir_final_fraction": sir_final_fraction(),
        "q8_pattern_waiting_hht": pattern_waiting(),
    }
    print(json.dumps(results, indent=2))
