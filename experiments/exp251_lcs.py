"""Exp251: LCS of two random strings (Chvatal-Sankoff constant).

Bit-parallel LCS (Hyyro): masks S[c] over positions of A as Python ints;
iterate over B: x = S[b] | u; u = x & ~(x - ((u << 1) | 1)).
popcount(u) is the LCS length.  Controls on the same trials: greedy
earliest-match (consumes a geometric(mean 2) stretch of B per match in
the binary case, so ~n/2) and the majority-character baseline
max_c min(countA_c, countB_c) (~n/2 binary, ~n/4 for 4 letters).
Superadditivity says E[LCS]/n approaches gamma from below.
"""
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
    """Independent O(n*m) DP for small inputs (tests)."""
    prev = [0] * (len(b) + 1)
    for ca in a:
        cur = [0]
        for j, cb in enumerate(b):
            cur.append(prev[j] + 1 if ca == cb else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def greedy_len(a, b):
    """Earliest-match greedy: scan B for each successive char of A."""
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
    from collections import Counter
    ca, cb = Counter(a), Counter(b)
    return max((min(ca[c], cb[c]) for c in set(ca) | set(cb)), default=0)


def gen(rng, n, alphabet, p_one=None):
    if p_one is None:
        return [rng.randrange(alphabet) for _ in range(n)]
    return [1 if rng.random() < p_one else 0 for _ in range(n)]


def run(label, seed, trials, n, alphabet=2, p_one=None):
    rng = random.Random(seed)
    lcs, greedy, maj = [], [], []
    for _ in range(trials):
        a = gen(rng, n, alphabet, p_one)
        b = gen(rng, n, alphabet, p_one)
        lcs.append(lcs_len(a, b))
        greedy.append(greedy_len(a, b))
        maj.append(majority_baseline(a, b))

    def fmt(vals):
        m = statistics.mean(vals)
        se = statistics.pstdev(vals) / trials ** 0.5
        return (f"{m / n:.4f}(len{m:.1f},SE{se / n:.4f},"
                f"sd{statistics.pstdev(vals):.2f},"
                f"med{statistics.median(vals) / n:.4f})")

    print(f"{label} n={n} trials={trials}: lcs/n={fmt(lcs)} "
          f"greedy/n={fmt(greedy)} majority/n={fmt(maj)}", flush=True)
    return lcs


def main():
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    t = lambda base: max(4, int(base * scale))
    run("binary-n250", 251001, t(400), 250)
    run("binary-n1000", 251002, t(300), 1000)
    run("binary-n4000", 251003, t(200), 4000)
    run("binary-n4000-altseed", 251103, t(200), 4000)
    run("alpha4-n4000", 251004, t(200), 4000, alphabet=4)
    run("p0.7-n4000", 251005, t(200), 4000, p_one=0.7)
    run("p0.9-n4000", 251006, t(200), 4000, p_one=0.9)


if __name__ == "__main__":
    main()
