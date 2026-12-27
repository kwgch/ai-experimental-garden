"""Exp247: suffix-array adjacent LCP of random strings.

Adjacent suffixes in lexicographic order share ~log_{1/q} n prefix,
random pairs share O(1), and the maximum adjacent LCP (longest
repeated substring) is ~2 log n.  Mean adjacent LCP is derived from
k-mer occupancy: #{adjacent pairs with LCP>=k} = (n-k+1) - D_k where
D_k = number of distinct k-mers.
SA by prefix doubling (numpy lexsort), LCP by Kasai.
"""
import math
import statistics
import sys

import numpy as np


def suffix_array(s):
    """s: np array of ints. Returns SA as np array."""
    n = len(s)
    sa = np.argsort(s, kind="stable")
    rank = np.empty(n, dtype=np.int64)
    rank[sa] = np.cumsum(np.concatenate(([0], s[sa[1:]] != s[sa[:-1]])))
    k = 1
    while rank[sa[-1]] < n - 1:
        second = np.where(sa + k < n, rank[np.minimum(sa + k, n - 1)] + 1, 0)
        sa = sa[np.lexsort((second, rank[sa]))]
        r = rank[sa]
        second_sorted = np.where(sa + k < n,
                                 rank[np.minimum(sa + k, n - 1)] + 1, 0)
        diff = np.concatenate(([0], (r[1:] != r[:-1]) |
                               (second_sorted[1:] != second_sorted[:-1])))
        rank[sa] = np.cumsum(diff)
        k *= 2
    return sa


def lcp_array(s, sa):
    """Kasai: lcp[i] = LCP length of suffixes sa[i], sa[i-1]; lcp[0]=0."""
    n = len(s)
    rank = np.empty(n, dtype=np.int64)
    rank[sa] = np.arange(n)
    lcp = np.zeros(n, dtype=np.int64)
    h = 0
    sl = s.tolist()
    sal = sa.tolist()
    rankl = rank.tolist()
    for i in range(n):
        r = rankl[i]
        if r == 0:
            continue
        j = sal[r - 1]
        while i + h < n and j + h < n and sl[i + h] == sl[j + h]:
            h += 1
        lcp[r] = h
        if h:
            h -= 1
    return lcp


def brute_lcp(s):
    """Independent implementation for small strings (tests)."""
    suffixes = sorted(range(len(s)), key=lambda i: s[i:])
    out = [0]
    for a, b in zip(suffixes, suffixes[1:]):
        h = 0
        while b + h < len(s) and a + h < len(s) and s[a + h] == s[b + h]:
            h += 1
        out.append(h)
    return suffixes, out


def trial_stats(rng, n, alphabet, p_one=None):
    if p_one is None:
        s = rng.integers(0, alphabet, size=n)
    else:
        s = (rng.random(n) < p_one).astype(np.int64)
    sa = suffix_array(s)
    lcp = lcp_array(s, sa)[1:]
    # distinct 16-mers (binary) via rolling base-2 code in uint64
    distinct16 = None
    if alphabet == 2 and n > 16:
        bits = s.astype(np.uint64)
        code = np.zeros(n - 15, dtype=np.uint64)
        for t in range(16):
            code = (code << np.uint64(1)) | bits[t:t + n - 15]
        distinct16 = len(np.unique(code)) / (n - 15)
    # random pairs LCP (sampled, capped comparison)
    pairs = []
    sl = s.tolist()
    for _ in range(2000):
        a, b = int(rng.integers(0, n)), int(rng.integers(0, n))
        if a == b:
            continue
        h = 0
        while a + h < n and b + h < n and sl[a + h] == sl[b + h]:
            h += 1
        pairs.append(h)
    return {
        "mean": float(lcp.mean()), "median": float(np.median(lcp)),
        "max": int(lcp.max()), "distinct16": distinct16,
        "pair_mean": statistics.mean(pairs),
    }


def run(label, seed, trials, n, alphabet, p_one=None):
    rng = np.random.default_rng(seed)
    rows = [trial_stats(rng, n, alphabet, p_one) for _ in range(trials)]
    def agg(key):
        vals = [r[key] for r in rows if r[key] is not None]
        m = statistics.mean(vals)
        se = statistics.pstdev(vals) / math.sqrt(len(vals)) if len(vals) > 1 else 0.0
        return m, se, statistics.pstdev(vals), statistics.median(vals)
    for key in ["mean", "median", "max", "distinct16", "pair_mean"]:
        if all(r[key] is None for r in rows):
            continue
        m, se, sd, med = agg(key)
        print(f"{label} {key}: mean={m:.4f} SE={se:.4f} sd_across={sd:.4f} "
              f"median_across={med:.4f} trials={trials} n={n}", flush=True)
    return rows


def main():
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    n = 65536
    t = max(2, int(60 * scale))
    run("binary", 247001, t, n, 2)
    run("binary-altseed", 247002, t, n, 2)
    run("alphabet4", 247003, t, n, 4)
    run("biased-p0.7", 247004, t, n, 2, p_one=0.7)
    # n robustness: mean should drop by ~2 when n/4 (log2)
    run("binary-n16384", 247005, t, 16384, 2)


if __name__ == "__main__":
    main()
