#!/usr/bin/env python3
"""exp411: xor filter peeling threshold.

3-hash xor filter construction = peeling a 3-uniform hypergraph
(segmented variant: one hash per third of the array).  Pilot
(n=5000): peeled fraction c=1.10->0.321, 1.15->0.405, 1.20->0.505,
1.23->0.875 (succ 0.67), 1.26->1.0.  Unsegmented nearly identical.
Alternative mechanism: 2-hash (graph) peeling needs c>2 and even at
c=2.3 peeled 0.9986 but full-peel success only 0.33 (residual
cycles).  8-bit fingerprint FP centre 1/256=0.00391 vs Bloom at
same 9.84 bits/key exp(-b ln2^2)=0.00885.
Centre check: n, reps, c explicit; peeled mean/median/sd and
success rate separated (near threshold mean is dragged by failed
cores while median is 1.0).
"""
import math
import os
import random
from collections import deque
from statistics import mean, median, pstdev

SCALE = float(os.environ.get("SCALE", "1"))


def make_edges(n, c, nhash, segmented, seed):
    rng = random.Random(seed)
    m = int(round(c * n))
    edges = []
    if segmented and nhash == 3:
        seg = m // 3
        for _ in range(n):
            edges.append((rng.randrange(seg),
                          seg + rng.randrange(seg),
                          2 * seg + rng.randrange(m - 2 * seg)))
    else:
        for _ in range(n):
            edges.append(tuple(rng.randrange(m) for _ in range(nhash)))
    return edges, m


def peel(edges, m):
    """Return (peeled_fraction, order) where order is list of
    (edge_id, singleton_slot) in peeling order."""
    n = len(edges)
    deg = [0] * m
    adj = [[] for _ in range(m)]
    for i, e in enumerate(edges):
        for v in e:
            deg[v] += 1
        for v in set(e):
            adj[v].append(i)
    alive = [True] * n
    q = deque(v for v in range(m) if deg[v] == 1)
    order = []
    while q:
        v = q.popleft()
        if deg[v] != 1:
            continue
        ei = None
        for i in adj[v]:
            if alive[i]:
                ei = i
                break
        if ei is None:
            continue
        alive[ei] = False
        order.append((ei, v))
        for u in edges[ei]:
            deg[u] -= 1
            if deg[u] == 1:
                q.append(u)
    return len(order) / n, order


def peel_fraction(n, c, nhash=3, segmented=True, seed=0):
    edges, m = make_edges(n, c, nhash, segmented, seed)
    return peel(edges, m)[0]


def splitmix64(x):
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return x ^ (x >> 31)


def key_hashes(key, m, salt):
    seg = m // 3
    h1 = splitmix64(key ^ salt)
    h2 = splitmix64(key ^ (salt + 0x1234567))
    h3 = splitmix64(key ^ (salt + 0x7654321))
    return (h1 % seg, seg + h2 % seg, 2 * seg + h3 % (m - 2 * seg),
            (h1 >> 56) & 0xFF)


def build_filter(n, c, salt):
    """Return (B, m) or None if peeling fails. Keys are 0..n-1."""
    m = int(round(c * n))
    hashes = [key_hashes(k, m, salt) for k in range(n)]
    edges = [(h[0], h[1], h[2]) for h in hashes]
    frac, order = peel(edges, m)
    if frac < 1.0:
        return None, m
    B = [0] * m
    for ei, slot in reversed(order):
        h = hashes[ei]
        val = h[3]
        for v in (h[0], h[1], h[2]):
            if v != slot:
                val ^= B[v]
        B[slot] = val
    return B, m


def query(B, m, key, salt):
    h = key_hashes(key, m, salt)
    return (B[h[0]] ^ B[h[1]] ^ B[h[2]]) == h[3]


def condition(n, c, nhash, segmented, reps, seed0, label):
    rs = [peel_fraction(n, c, nhash, segmented, seed0 + r)
          for r in range(reps)]
    succ = sum(1 for r in rs if r == 1.0) / reps
    print(f"{label} n={n} c={c} nhash={nhash} seg={segmented} reps={reps} "
          f"succ={succ:.3f} peeled_mean={mean(rs):.4f} "
          f"peeled_median={median(rs):.4f} sd={pstdev(rs):.4f} "
          f"min={min(rs):.4f}", flush=True)
    return rs


def main():
    n = max(1000, int(20000 * SCALE))
    reps = max(4, int(24 * SCALE)) if SCALE < 1 else 24
    seg_results = {}
    for c in (1.10, 1.15, 1.20, 1.23, 1.26):
        seg_results[c] = condition(n, c, 3, True, reps, 411000,
                                   "segmented")
    for c in (1.20, 1.30):
        condition(n, c, 3, False, reps, 412000, "unsegmented")
    for c in (1.80, 2.30):
        condition(n, c, 2, False, reps, 413000, "two-hash")
    # finite-n at c=1.23 (robustness)
    for nn, rr in ((500, 48), (2000, 48)):
        condition(nn, 1.23, 3, True, max(4, int(rr * SCALE)) if SCALE < 1 else rr,
                  414000, "finite-n")
    # fingerprint FP on a successfully built filter, c=1.26
    nf = max(1000, int(20000 * SCALE))
    salt = 0
    while True:
        B, m = build_filter(nf, 1.26, salt)
        if B is not None:
            break
        salt += 1
    members_ok = sum(1 for k in range(nf) if query(B, m, k, salt))
    nq = max(5000, int(200000 * SCALE))
    fp = sum(1 for k in range(nf, nf + nq) if query(B, m, k, salt))
    bits_per_key = 1.26 * 8
    bloom_fp = math.exp(-bits_per_key * math.log(2) ** 2)
    # Bloom centre at the textbook 9.84 bits/key (c=1.23)
    bloom_984 = math.exp(-9.84 * math.log(2) ** 2)
    print(f"filter n={nf} c=1.26 salt_tries={salt + 1} "
          f"members_ok={members_ok}/{nf} fp={fp}/{nq}={fp / nq:.5f} "
          f"fp_centre={1/256:.5f} bits_per_key={bits_per_key:.2f} "
          f"bloom_fp_same_bits={bloom_fp:.5f} "
          f"bloom_fp_9.84bits={bloom_984:.5f} "
          f"ratio_984={bloom_984 / (fp / nq):.3f}", flush=True)


if __name__ == "__main__":
    main()
