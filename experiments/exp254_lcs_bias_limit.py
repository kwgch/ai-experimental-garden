"""Exp254 (follow-up, Uncertainty253): LCS deficit 1-gamma(p) as p->1.

Exp251 measured gamma(0.5)=0.8094, gamma(0.7)=0.8376, gamma(0.9)=0.9223;
a power-law fit deficit ~ q^0.67 (q=1-p) extrapolates below the majority
floor gamma >= p - sqrt(pq/(pi n)) for q<=0.02, so it cannot persist.
This measures p=0.95/0.98/0.99 against majority and greedy controls on
the same trials, plus n=1000 robustness.  Bit-parallel LCS (Hyyro).
"""
import math
import random
import statistics
import sys


def lcs_len(a, b):
    masks = {}
    for i, ch in enumerate(a):
        masks[ch] = masks.get(ch, 0) | (1 << i)
    u = 0
    for ch in b:
        x = masks.get(ch, 0) | u
        u = x & ~(x - ((u << 1) | 1))
    return bin(u).count("1")


def lcs_dp(a, b):
    prev = [0] * (len(b) + 1)
    for ca in a:
        cur = [0]
        for j, cb in enumerate(b):
            cur.append(prev[j] + 1 if ca == cb else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def greedy_len(a, b):
    j = 0
    got = 0
    for ca in a:
        while j < len(b) and b[j] != ca:
            j += 1
        if j >= len(b):
            break
        got += 1
        j += 1
    return got


def majority_baseline(a, b):
    return max(min(a.count(c), b.count(c)) for c in (0, 1))


def run(label, seed, trials, n, p):
    rng = random.Random(seed)
    lcs, greedy, maj = [], [], []
    for _ in range(trials):
        a = [1 if rng.random() < p else 0 for _ in range(n)]
        b = [1 if rng.random() < p else 0 for _ in range(n)]
        lcs.append(lcs_len(a, b))
        greedy.append(greedy_len(a, b))
        maj.append(majority_baseline(a, b))

    def fmt(vals):
        mean = statistics.mean(vals)
        se = statistics.pstdev(vals) / trials ** 0.5
        return (f"{mean / n:.4f}(SE{se / n:.4f},sd{statistics.pstdev(vals):.2f},"
                f"med{statistics.median(vals) / n:.4f})")

    deficit = 1.0 - statistics.mean(lcs) / n
    print(f"{label} n={n} p={p} trials={trials}: lcs/n={fmt(lcs)} "
          f"greedy/n={fmt(greedy)} majority/n={fmt(maj)} "
          f"deficit={deficit:.4f} deficit/q={deficit / (1 - p):.3f}",
          flush=True)
    return statistics.mean(lcs) / n


def main():
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    t = lambda base: max(4, int(base * scale))
    g90 = run("p0.90", 254001, t(200), 4000, 0.90)
    run("p0.95", 254002, t(200), 4000, 0.95)
    run("p0.98", 254003, t(200), 4000, 0.98)
    g99 = run("p0.99", 254004, t(200), 4000, 0.99)
    run("p0.99-altseed", 254104, t(200), 4000, 0.99)
    run("p0.98-n1000", 254005, t(200), 1000, 0.98)
    exponent = math.log((1 - g99) / (1 - g90)) / math.log(0.01 / 0.10)
    print(f"effective-exponent q0.10->0.01: {exponent:.3f}", flush=True)


if __name__ == "__main__":
    main()
