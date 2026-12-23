#!/usr/bin/env python3
"""Independent replication of experiment 010 using only the standard library."""

import random
import statistics


N = 8
SIZE = 1 << N
SHUFFLES = 200
SEED = 20261228


def lz78_phrases(bits):
    dictionary = set()
    phrase = ""
    count = 0
    for bit in bits:
        phrase += str(bit)
        if phrase not in dictionary:
            dictionary.add(phrase)
            count += 1
            phrase = ""
    return count + bool(phrase)


def reverse_bits(x):
    return int(f"{x:0{N}b}"[::-1], 2)


def main():
    inputs = list(range(SIZE))
    functions = {
        "parity": lambda x: x.bit_count() % 2,
        "majority": lambda x: int(x.bit_count() > N // 2),
        "dictator": lambda x: x & 1,
        "constant 0": lambda x: 0,
    }
    orders = {
        "natural": inputs,
        "Gray": [i ^ (i >> 1) for i in inputs],
        "popcount": sorted(inputs, key=lambda x: (x.bit_count(), x)),
        "bit reversal": [reverse_bits(i) for i in inputs],
    }
    rng = random.Random(SEED)
    shuffled_orders = []
    for _ in range(SHUFFLES):
        order = inputs.copy()
        rng.shuffle(order)
        shuffled_orders.append(order)

    print("| function | natural | Gray | popcount | bit reversal | oracle | shuffle median (min–max) |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for name, function in functions.items():
        counts = [
            lz78_phrases(function(x) for x in order)
            for order in orders.values()
        ]
        oracle = lz78_phrases(function(x) for x in sorted(inputs, key=function))
        shuffled = [
            lz78_phrases(function(x) for x in order) for order in shuffled_orders
        ]
        values = " | ".join(map(str, counts))
        print(
            f"| {name} | {values} | {oracle} | "
            f"{statistics.median(shuffled):g} ({min(shuffled)}–{max(shuffled)}) |"
        )


if __name__ == "__main__":
    main()
