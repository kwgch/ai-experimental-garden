#!/usr/bin/env python3
"""Experiment 010: is scan order a projection?

Exp009 found parity (max sensitivity) has LZ78 phrase count 53 in
natural input order, near the p=0.5 random median 59, because its
truth table in that order is the Thue-Morse sequence, not alternating.
This experiment varies only the scan order of the same truth tables:
natural, Gray code, popcount-sorted, bit-reversal, output-sorted
(oracle), and random shuffles. Functions: parity, majority, dictator,
constant0, plus the p=0.5 random population of exp009 (seed 20261227,
regenerated identically) as a control: any fixed order is a fixed
permutation of an iid table, so its phrase-count distribution should
not move.
"""
import random
import statistics

N = 8
SIZE = 1 << N
SEED_POPULATION = 20261227  # same stream as exp009; p=0.5 is 3rd stratum
SEED_SHUFFLE = 20261228
PER_BIAS = 400
SHUFFLES = 200


def lz78_phrases(bits):
    """LZ78 phrase count; same definition as exp009."""
    dictionary = set()
    count = 0
    i = 0
    n = len(bits)
    while i < n:
        length = 1
        while (i + length <= n
               and tuple(bits[i:i + length]) in dictionary):
            length += 1
        length = min(length, n - i)
        dictionary.add(tuple(bits[i:i + length]))
        count += 1
        i += length
    return count


def popcount(x):
    return bin(x).count("1")


def bit_reverse(x, n=N):
    r = 0
    for _ in range(n):
        r = (r << 1) | (x & 1)
        x >>= 1
    return r


def orders():
    """Fixed scan orders as lists of input indices."""
    return {
        "natural": list(range(SIZE)),
        "gray": [i ^ (i >> 1) for i in range(SIZE)],
        "popcount": sorted(range(SIZE), key=lambda x: (popcount(x), x)),
        "bitrev": [bit_reverse(i) for i in range(SIZE)],
    }


def structured_tables():
    return {
        "parity": [popcount(x) % 2 for x in range(SIZE)],
        "majority": [1 if popcount(x) > N // 2 else 0
                     for x in range(SIZE)],
        "dictator": [(x >> 0) & 1 for x in range(SIZE)],
        "constant0": [0] * SIZE,
    }


def runs(bits):
    return 1 + sum(1 for a, b in zip(bits, bits[1:]) if a != b)


def main():
    ords = orders()
    tables = structured_tables()
    for name, table in tables.items():
        parts = []
        for oname, order in ords.items():
            seq = [table[x] for x in order]
            parts.append(f"{oname}={lz78_phrases(seq)}(runs={runs(seq)})")
        oracle = sorted(table)
        parts.append(f"oracle_sorted={lz78_phrases(oracle)}")
        print(f"{name}: " + " ".join(parts))

    # Random shuffles of the parity table (selection effect included).
    rng = random.Random(SEED_SHUFFLE)
    parity = tables["parity"]
    counts = []
    for _ in range(SHUFFLES):
        seq = list(parity)
        rng.shuffle(seq)
        counts.append(lz78_phrases(seq))
    counts.sort()
    print(f"parity shuffles n={SHUFFLES} seed={SEED_SHUFFLE}: "
          f"min={counts[0]} p10={counts[SHUFFLES // 10]} "
          f"median={statistics.median(counts)} "
          f"p90={counts[9 * SHUFFLES // 10]} max={counts[-1]}")

    # Control: p=0.5 random population from exp009's stream. The first
    # two strata (p=0.1, 0.3) are consumed to reach the same tables.
    rng = random.Random(SEED_POPULATION)
    for p in (0.1, 0.3, 0.5):
        pop = [[1 if rng.random() < p else 0 for _ in range(SIZE)]
               for _ in range(PER_BIAS)]
    for oname, order in ords.items():
        vals = [lz78_phrases([t[x] for x in order]) for t in pop]
        print(f"random_p05 {oname}: median={statistics.median(vals)} "
              f"mean={statistics.mean(vals):.2f}")


if __name__ == "__main__":
    main()
