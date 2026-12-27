#!/usr/bin/env python3
"""exp275: Huffman redundancy vs entropy.

Deterministic exact computation (no sampling noise):
- Bernoulli p: entropy vs Huffman length (integer-length constraint)
- dyadic distribution: redundancy exactly 0
- Zipf alpha=1, 1024 symbols: redundancy from fractional parts
- block Huffman for Bernoulli p=0.1, block 10/20 (alternative mechanism)
- mismatched design distribution: KL penalty asymmetry (robustness)
Center check: symbol count, block size; mean length is exact, no median.
"""
import heapq
import itertools
import math


def entropy(probs):
    return -sum(p * math.log2(p) for p in probs if p > 0)


def huffman_lengths(probs):
    """Code lengths per symbol. Single symbol gets length 1 by convention here
    only when there are 2 symbols; for 1 symbol length 0."""
    n = len(probs)
    if n == 1:
        return [0]
    counter = itertools.count()
    # node = (weight, tie, symbol or None, left, right)
    heap = [(p, next(counter), i, None, None) for i, p in enumerate(probs)]
    heapq.heapify(heap)
    while len(heap) > 1:
        a = heapq.heappop(heap)
        b = heapq.heappop(heap)
        heapq.heappush(heap, (a[0] + b[0], next(counter), None, a, b))
    lengths = [0] * n
    stack = [(heap[0], 0)]
    while stack:
        node, depth = stack.pop()
        if node[2] is not None:
            lengths[node[2]] = depth
        else:
            stack.append((node[3], depth + 1))
            stack.append((node[4], depth + 1))
    return lengths


def expected_length(probs, lengths):
    return sum(p * l for p, l in zip(probs, lengths))


def zipf(alpha, n):
    w = [k ** (-alpha) for k in range(1, n + 1)]
    s = sum(w)
    return [x / s for x in w]


def block_probs(p, block):
    """Probabilities of all 2^block sequences with Bernoulli(p) ones."""
    probs = []
    for mask in range(1 << block):
        k = bin(mask).count("1")
        probs.append((p ** k) * ((1 - p) ** (block - k)))
    return probs


def main():
    print("== Bernoulli single symbol ==")
    for p in (0.01, 0.1, 0.3, 0.5):
        probs = [p, 1 - p]
        h = entropy(probs)
        L = expected_length(probs, huffman_lengths(probs))
        print(f"p={p}: H={h:.6f} L={L:.6f} L/H={L/h:.4f} redundancy={L-h:.6f}")

    print("== dyadic ==")
    probs = [2.0 ** -k for k in range(1, 9)] + [2.0 ** -8]
    h = entropy(probs)
    lengths = huffman_lengths(probs)
    L = expected_length(probs, lengths)
    print(f"symbols={len(probs)} H={h:.6f} L={L:.6f} redundancy={L-h:.2e} lengths={lengths}")

    print("== Zipf alpha=1, n=1024 ==")
    probs = zipf(1.0, 1024)
    h = entropy(probs)
    L = expected_length(probs, huffman_lengths(probs))
    print(f"H={h:.6f} L={L:.6f} redundancy={L-h:.6f}")
    # Shannon lengths ceil(-log2 p) as a non-optimal prefix alternative
    shannon = [math.ceil(-math.log2(p)) for p in probs]
    print(f"Shannon-length L={expected_length(probs, shannon):.6f}")

    print("== block Huffman, Bernoulli p=0.1 ==")
    h1 = entropy([0.1, 0.9])
    print(f"single-symbol H={h1:.6f}")
    for block in (1, 2, 5, 10, 20):
        probs = block_probs(0.1, block)
        L = expected_length(probs, huffman_lengths(probs))
        print(f"block={block}: L/block={L/block:.6f} redundancy/symbol={L/block-h1:.6f} "
              f"(bound {1/block:.3f})")

    print("== mismatched design, n=1024 ==")
    for true_a, design_a in ((1.0, 2.0), (2.0, 1.0), (1.0, 0.0), (2.0, 0.0)):
        true_p = zipf(true_a, 1024)
        design_p = zipf(design_a, 1024)
        lengths = huffman_lengths(design_p)
        L = expected_length(true_p, lengths)
        h = entropy(true_p)
        kl = sum(p * math.log2(p / q) for p, q in zip(true_p, design_p))
        print(f"true alpha={true_a} design alpha={design_a}: H={h:.6f} KL={kl:.6f} "
              f"H+KL={h+kl:.6f} L={L:.6f} excess_over_H={L-h:.6f}")

    print("== robustness: n=256 mismatch direction ==")
    for true_a, design_a in ((1.0, 2.0), (2.0, 1.0)):
        true_p = zipf(true_a, 256)
        design_p = zipf(design_a, 256)
        L = expected_length(true_p, huffman_lengths(design_p))
        print(f"true alpha={true_a} design alpha={design_a}: H={entropy(true_p):.6f} L={L:.6f}")


if __name__ == "__main__":
    main()
