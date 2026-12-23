#!/usr/bin/env python3
"""Experiment 009: is agreement between evaluation axes a population artifact?

Substrate change from CA rules (exp002/004/007) to random Boolean
functions on n=8 inputs. Metrics per function, from its 256-bit truth
table (x = 0..255, variable i is bit i of x):
  - LZ78 phrase count of the truth-table bitstring (compression axis)
  - average sensitivity = total influence (sensitivity axis)
  - low-degree Fourier weight W^{<=1} (+-1 encoding)
  - noise stability at rho = 0.9
Population: output bias p in {0.1, 0.3, 0.5, 0.7, 0.9}, 400 each,
seed 20261227. Correlations are computed on the mixture and within
the p = 0.5 stratum. Structured functions (parity, majority, AND, OR,
dictator) are reported separately.
"""
import math
import random
import statistics

N = 8
SIZE = 1 << N
BIASES = (0.1, 0.3, 0.5, 0.7, 0.9)
PER_BIAS = 400
SEED = 20261227
RHO = 0.9


def lz78_phrases(bits):
    """Number of phrases in the LZ78 parse of a bit sequence.

    Greedy parse: each phrase is the longest prefix already in the
    dictionary plus one new bit; that phrase joins the dictionary.
    A trailing remainder that is already in the dictionary counts as
    one final phrase.
    """
    dictionary = set()
    count = 0
    i = 0
    n = len(bits)
    while i < n:
        # Longest prefix of the suffix already in the dictionary,
        # plus one new bit (or the whole remainder, if it is known).
        length = 1
        while (i + length <= n
               and tuple(bits[i:i + length]) in dictionary):
            length += 1
        length = min(length, n - i)
        dictionary.add(tuple(bits[i:i + length]))
        count += 1
        i += length
    return count


def avg_sensitivity(table, n=N):
    total = 0
    for x in range(len(table)):
        fx = table[x]
        for i in range(n):
            if table[x ^ (1 << i)] != fx:
                total += 1
    return total / len(table)


def fourier_weights(table, n=N):
    """Squared Fourier coefficients by degree, +-1 encoding.

    fhat(S) = E_x[(-1)^{f(x)} * (-1)^{<S,x>}]; returns list w where
    w[d] = sum_{|S|=d} fhat(S)^2. Parseval: sum(w) = 1.
    """
    size = len(table)
    a = [1.0 if b == 0 else -1.0 for b in table]
    # Walsh-Hadamard transform (unnormalised).
    h = 1
    while h < size:
        for i in range(0, size, h * 2):
            for j in range(i, i + h):
                u, v = a[j], a[j + h]
                a[j] = u + v
                a[j + h] = u - v
        h *= 2
    w = [0.0] * (n + 1)
    for s in range(size):
        deg = bin(s).count("1")
        w[deg] += (a[s] / size) ** 2
    return w


def metrics(table):
    w = fourier_weights(table)
    return {
        "lz78": lz78_phrases(table),
        "sens": avg_sensitivity(table),
        "w_le1": w[0] + w[1],
        "noise_stab": sum((RHO ** d) * w[d] for d in range(len(w))),
        "bias": sum(table) / len(table),
    }


def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            r[order[k]] = avg
        i = j + 1
    return r


def spearman(xs, ys):
    rx, ry = ranks(xs), ranks(ys)
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx)
                    * sum((b - my) ** 2 for b in ry))
    return num / den


def structured_tables():
    tables = {}
    tables["parity"] = [bin(x).count("1") % 2 for x in range(SIZE)]
    tables["majority"] = [1 if bin(x).count("1") > N // 2 else 0
                          for x in range(SIZE)]
    tables["and"] = [1 if x == SIZE - 1 else 0 for x in range(SIZE)]
    tables["or"] = [0 if x == 0 else 1 for x in range(SIZE)]
    tables["dictator"] = [(x >> 0) & 1 for x in range(SIZE)]
    tables["constant0"] = [0] * SIZE
    return tables


def main():
    rng = random.Random(SEED)
    rows = []  # (p, metrics)
    for p in BIASES:
        for _ in range(PER_BIAS):
            table = [1 if rng.random() < p else 0 for _ in range(SIZE)]
            rows.append((p, metrics(table)))

    def corr(subset, a, b):
        return spearman([m[a] for _, m in subset],
                        [m[b] for _, m in subset])

    print(f"n={N} biases={BIASES} per_bias={PER_BIAS} seed={SEED}")
    for p in BIASES:
        sub = [m for q, m in rows if q == p]
        print(f"p={p}: sens mean={statistics.mean(m['sens'] for m in sub):.3f} "
              f"(theory {N * 2 * p * (1 - p):.2f}) "
              f"lz78 median={statistics.median(m['lz78'] for m in sub)} "
              f"lz78 mean={statistics.mean(m['lz78'] for m in sub):.2f} "
              f"spearman(lz78,sens)={corr([(p, m) for m in sub], 'lz78', 'sens'):.3f}")
    print(f"mixture spearman(lz78,sens)={corr(rows, 'lz78', 'sens'):.3f}")
    half = [(p, m) for p, m in rows if p == 0.5]
    print(f"p=0.5 spearman(lz78,sens)={corr(half, 'lz78', 'sens'):.3f}")
    print(f"mixture spearman(w_le1,noise_stab)="
          f"{corr(rows, 'w_le1', 'noise_stab'):.3f}")
    print(f"p=0.5 spearman(w_le1,noise_stab)="
          f"{corr(half, 'w_le1', 'noise_stab'):.3f}")
    print(f"mixture spearman(lz78,w_le1)={corr(rows, 'lz78', 'w_le1'):.3f}")
    print(f"p=0.5 spearman(lz78,w_le1)={corr(half, 'lz78', 'w_le1'):.3f}")
    print(f"mixture spearman(sens,noise_stab)="
          f"{corr(rows, 'sens', 'noise_stab'):.3f}")
    median_lz_half = statistics.median(m["lz78"] for _, m in half)
    for name, table in structured_tables().items():
        m = metrics(table)
        print(f"{name}: sens={m['sens']:.3f} lz78={m['lz78']} "
              f"lz78/median_p05={m['lz78'] / median_lz_half:.3f} "
              f"w_le1={m['w_le1']:.3f} noise_stab={m['noise_stab']:.3f} "
              f"bias={m['bias']:.3f}")


if __name__ == "__main__":
    main()
