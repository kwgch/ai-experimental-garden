"""exp574 follow-up: real Haar (beta=1) deficit and random Clifford
stabilizer-state entanglement (integer-bit quantization vs Haar).

Stabilizer tableau: n generators, each a Pauli string encoded as
(x_bits, z_bits) over n qubits. Conjugation rules:
  H on q: swap x_q, z_q
  S on q: z_q ^= x_q
  CNOT c->t: x_t ^= x_c ; z_c ^= z_t
Entropy of subset A (bits): S_A = rank_GF2(generator matrix restricted
to A columns) - |A|.  Checked on product state (0) and Bell pair (1).
Random circuit: brickwork layers of random single-qubit Cliffords
(H/S sequences) + CNOTs on alternating bonds.
"""
import math
import random
import statistics

from exp573_page_curve import sample_entropies, summarize


def gf2_rank(rows):
    rows = [r for r in rows if r]
    rank = 0
    while rows:
        piv = max(rows, key=lambda r: r.bit_length())
        rows.remove(piv)
        rank += 1
        rows = [r ^ piv if (r >> (piv.bit_length() - 1)) & 1 else r for r in rows]
        rows = [r for r in rows if r]
    return rank


def stabilizer_entropy(gens, n, m):
    """gens: list of (x, z) int bitmasks over n qubits. A = first m qubits."""
    mask = (1 << m) - 1
    rows = [((x & mask) << m) | (z & mask) for (x, z) in gens]
    return gf2_rank(rows) - m


def apply_h(gens, q):
    return [((x & ~(1 << q)) | (((z >> q) & 1) << q),
             (z & ~(1 << q)) | (((x >> q) & 1) << q)) for (x, z) in gens]


def apply_s(gens, q):
    return [(x, z ^ (((x >> q) & 1) << q)) for (x, z) in gens]


def apply_cnot(gens, c, t):
    out = []
    for (x, z) in gens:
        x2 = x ^ (((x >> c) & 1) << t)
        z2 = z ^ (((z >> t) & 1) << c)
        out.append((x2, z2))
    return out


def random_clifford_state(n, layers, rng):
    gens = [(0, 1 << i) for i in range(n)]  # |0...0>, generators Z_i
    for layer in range(layers):
        for q in range(n):
            for _ in range(rng.randrange(3)):
                gens = apply_h(gens, q) if rng.random() < 0.5 else apply_s(gens, q)
        start = layer % 2
        for c in range(start, n - 1, 2):
            if rng.random() < 0.5:
                gens = apply_cnot(gens, c, c + 1)
            else:
                gens = apply_cnot(gens, c + 1, c)
    return gens


def main():
    print("== real Haar n=12 ==")
    for m in (3, 6):
        A, B = 2 ** m, 2 ** (12 - m)
        sv, s2 = sample_entropies(A, B, 600, seed=574000 + m, real=True)
        summarize(f"real m={m} S_vN", sv, m * math.log(2))
        if m == 6:
            summarize("real m=6 S_Renyi2", s2, m * math.log(2))
    print("== random Clifford stabilizer n=12, m=6 (bits) ==")
    for layers in (2, 5, 20, 60):
        rng = random.Random(574100 + layers)
        vals = [stabilizer_entropy(random_clifford_state(12, layers, rng), 12, 6)
                for _ in range(2000)]
        mean = statistics.mean(vals)
        sd = statistics.pstdev(vals)
        frac_max = sum(1 for v in vals if v == 6) / len(vals)
        dist = {k: vals.count(k) / len(vals) for k in sorted(set(vals))}
        print(f"layers={layers}: mean={mean:.4f} sd={sd:.4f} median={statistics.median(vals)} "
              f"frac6={frac_max:.4f} dist={ {k: round(v,4) for k,v in dist.items()} }")
    print("== Clifford m=3, layers=20 ==")
    rng = random.Random(574200)
    vals = [stabilizer_entropy(random_clifford_state(12, 20, rng), 12, 3) for _ in range(2000)]
    print(f"m=3 mean={statistics.mean(vals):.4f} sd={statistics.pstdev(vals):.4f} "
          f"frac3={sum(1 for v in vals if v==3)/len(vals):.4f}")


if __name__ == "__main__":
    main()
