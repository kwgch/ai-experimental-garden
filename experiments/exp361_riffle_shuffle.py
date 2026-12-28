"""exp361: riffle shuffle TV cutoff, exact via Eulerian numbers + GSR simulation.

P(specific perm with r rising sequences after k riffles, a=2^k)
  = C(a+n-r, n) / a^n   (Bayer-Diaconis)
Count of perms with r rising sequences = Eulerian A(n, r-1).
Also: rising-seq mean/adjacency/fixed points by inverse-label simulation,
perfect out/in shuffle periods, fixed-cut vs binomial-cut (rising-seq TV
proxy at n=52, exact TV at n=8 by distribution DP).
"""
import os, random, statistics
from fractions import Fraction
from math import comb, factorial, log2
from collections import Counter

SCALE = float(os.environ.get("EXP361_SCALE", "1"))
REPS = max(2000, int(40000 * SCALE))

def eulerian(n):
    """A(n,m) for m=0..n-1 descents."""
    row = [1]
    for i in range(2, n + 1):
        new = [0] * i
        for m in range(i):
            # A(i,m) = (i-m) A(i-1,m-1) + (m+1) A(i-1,m)
            a = row[m - 1] * (i - m) if m > 0 else 0
            b = row[m] * (m + 1) if m < len(row) else 0
            new[m] = a + b
        row = new
    return row

def tv_exact(n, k):
    a = 2 ** k
    A = eulerian(n)
    total = Fraction(0)
    denom = a ** n
    for m, cnt in enumerate(A):
        r = m + 1
        p = Fraction(comb(a + n - r, n), denom)
        total += cnt * abs(p - Fraction(1, factorial(n)))
    return float(total / 2)

def crossing(n, ks=range(1, 16)):
    prev_k, prev_tv = None, None
    for k in ks:
        tv = tv_exact(n, k)
        if prev_tv is not None and prev_tv >= 0.5 >= tv:
            return prev_k + (prev_tv - 0.5) / (prev_tv - tv)
        prev_k, prev_tv = k, tv
    return None

def gsr_stats(n, k, reps, seed):
    """Inverse riffle: iid labels in [2^k], stable sort by label."""
    rng = random.Random(seed)
    a = 2 ** k
    rs, adjs, fixeds = [], [], []
    for _ in range(reps):
        labels = [rng.randrange(a) for _ in range(n)]
        deck = sorted(range(n), key=lambda i: labels[i])  # stable
        pos = [0] * n
        for p, card in enumerate(deck):
            pos[card] = p
        rs.append(1 + sum(1 for i in range(n - 1) if labels[i + 1] < labels[i]))
        adjs.append(sum(1 for i in range(n - 1) if pos[i + 1] == pos[i] + 1) / (n - 1))
        fixeds.append(sum(1 for i in range(n) if pos[i] == i))
    return rs, adjs, fixeds

def perfect_period(n, kind):
    deck = list(range(n))
    start = deck[:]
    for step in range(1, 10000):
        half = n // 2
        top, bot = deck[:half], deck[half:]
        out = []
        pairs = zip(bot, top) if kind == "in" else zip(top, bot)
        for x, y in pairs:
            out += [x, y]
        deck = out
        if deck == start:
            return step
    return None

def fixed_cut_rising_tv(n, k, reps, seed):
    """Rising-sequence distribution TV (lower bound / proxy for perm TV),
    fixed cut n/2 each riffle vs binomial (GSR labels). Simulated r dist."""
    rng = random.Random(seed)
    def rising_of_deck(deck):
        pos = [0] * n
        for p, c in enumerate(deck):
            pos[c] = p
        return 1 + sum(1 for i in range(n - 1) if pos[i + 1] < pos[i])
    cnt_fixed, cnt_binom = Counter(), Counter()
    for _ in range(reps):
        deck = list(range(n))
        for _ in range(k):
            top, bot = deck[: n // 2], deck[n // 2:]
            out, i, j = [], 0, 0
            while i < len(top) and j < len(bot):
                # drop proportional to remaining pile sizes (GSR interleaving)
                if rng.random() < (len(top) - i) / (len(top) - i + len(bot) - j):
                    out.append(top[i]); i += 1
                else:
                    out.append(bot[j]); j += 1
            out += top[i:] + bot[j:]
            deck = out
        cnt_fixed[rising_of_deck(deck)] += 1
        labels = [rng.randrange(2 ** k) for _ in range(n)]
        cnt_binom[1 + sum(1 for i in range(n - 1) if labels[i + 1] < labels[i])] += 1
    # uniform-perm rising distribution exact
    A = eulerian(n)
    uni = {m + 1: c / factorial(n) for m, c in enumerate(A)}
    def tv(cnt):
        return 0.5 * sum(abs(cnt.get(r, 0) / reps - uni.get(r, 0.0))
                         for r in set(uni) | set(cnt))
    return tv(cnt_fixed), tv(cnt_binom)

def exact_tv_small(n, k, fixed):
    """Exact perm-distribution TV for small n by DP over permutations."""
    from itertools import combinations
    dist = {tuple(range(n)): 1.0}
    for _ in range(k):
        new = Counter()
        cuts = [n // 2] if fixed else list(range(n + 1))
        for deck, prob in dist.items():
            for cut in cuts:
                pc = prob if fixed else prob * comb(n, cut) / 2 ** n
                top, bot = deck[:cut], deck[cut:]
                # all interleavings, each equally likely given cut (GSR)
                for top_pos in combinations(range(n), cut):
                    out = [None] * n
                    for p, c in zip(top_pos, top):
                        out[p] = c
                    it = iter(bot)
                    out = [c if c is not None else next(it) for c in out]
                    new[tuple(out)] += pc / comb(n, cut)
        dist = new
    uni = 1.0 / factorial(n)
    tv = sum(abs(p - uni) for p in dist.values()) + (factorial(n) - len(dist)) * uni
    return tv / 2

def main():
    for n in (26, 52, 104):
        tvs = {k: tv_exact(n, k) for k in range(1, 13)}
        print(f"n={n} TV " + " ".join(f"k{k}={v:.4f}" for k, v in tvs.items()), flush=True)
        print(f"n={n} crossing0.5={crossing(n):.3f} (3/2)log2n={1.5*log2(n):.3f}", flush=True)
    print(f"TV ratio 8/7 n52 = {tv_exact(52,8)/tv_exact(52,7):.4f}", flush=True)
    for k in (1, 5, 7, 8):
        rs, adjs, fixeds = gsr_stats(52, k, REPS, 361000 + k)
        se_r = statistics.pstdev(rs) / REPS ** 0.5
        print(f"GSR n52 k{k} reps{REPS} rising mean={statistics.mean(rs):.3f}(se{se_r:.3f}) "
              f"median={statistics.median(rs)} sd={statistics.pstdev(rs):.3f} "
              f"adjacency={statistics.mean(adjs):.4f} fixed mean={statistics.mean(fixeds):.3f} "
              f"median={statistics.median(fixeds)}", flush=True)
    for kind in ("out", "in"):
        print(f"perfect {kind}-shuffle n52 period={perfect_period(52, kind)}", flush=True)
    tf, tb = fixed_cut_rising_tv(52, 7, REPS // 2, 361777)
    print(f"rising-seq TV proxy n52 k7 fixed-cut={tf:.4f} binomial={tb:.4f} diff={tf-tb:+.4f}", flush=True)
    for k in (4, 5):
        print(f"exact TV n8 k{k} fixed={exact_tv_small(8,k,True):.4f} "
              f"binomial={exact_tv_small(8,k,False):.4f}", flush=True)

if __name__ == "__main__":
    main()
