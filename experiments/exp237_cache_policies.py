"""Exp237: cache replacement under IRM Zipf requests.
LRU vs FIFO vs LFU vs Belady OPT vs static top-C; Che approximation;
loop-scan robustness (C+1 cycle)."""
import heapq
import math
import sys
from collections import OrderedDict, deque

import numpy as np


def zipf_probs(n, alpha):
    w = (np.arange(1, n + 1, dtype=float)) ** (-alpha)
    return w / w.sum()


def che_hit(probs, c):
    lo, hi = 0.0, 1e12
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        occ = float(np.sum(1.0 - np.exp(-probs * mid)))
        if occ < c:
            lo = mid
        else:
            hi = mid
    t = 0.5 * (lo + hi)
    return float(np.sum(probs * (1.0 - np.exp(-probs * t))))


def run_lru(req, c, warm):
    cache = OrderedDict()
    hits = tot = 0
    block_hits = []
    bh = bt = 0
    for i, r in enumerate(req):
        r = int(r)
        hit = r in cache
        if hit:
            cache.move_to_end(r)
        else:
            cache[r] = 1
            if len(cache) > c:
                cache.popitem(last=False)
        if i >= warm:
            hits += hit
            tot += 1
            bh += hit
            bt += 1
            if bt == 10000:
                block_hits.append(bh / bt)
                bh = bt = 0
    return hits / tot, block_hits


def run_fifo(req, c, warm):
    cache = set()
    q = deque()
    hits = tot = 0
    for i, r in enumerate(req):
        r = int(r)
        hit = r in cache
        if not hit:
            if len(cache) >= c:
                cache.discard(q.popleft())
            cache.add(r)
            q.append(r)
        if i >= warm:
            hits += hit
            tot += 1
    return hits / tot


def run_lfu(req, c, warm, n):
    """Evict min (count, last_access); counts include hits, from t=0."""
    counts = np.zeros(n, dtype=np.int64)
    last = np.full(n, -1, dtype=np.int64)
    cache = set()
    heap = []  # (count, last, item) lazy entries
    hits = tot = 0
    for i, r in enumerate(req):
        r = int(r)
        hit = r in cache
        counts[r] += 1
        last[r] = i
        if hit:
            heapq.heappush(heap, (int(counts[r]), i, r))
        else:
            if len(cache) >= c:
                while True:
                    cnt, la, victim = heapq.heappop(heap)
                    if victim in cache and counts[victim] == cnt and last[victim] == la:
                        break
                cache.discard(victim)
            cache.add(r)
            heapq.heappush(heap, (int(counts[r]), i, r))
        if i >= warm:
            hits += hit
            tot += 1
    return hits / tot


def run_opt(req, c, warm, n):
    """Belady: evict farthest next use (lazy max-heap via negation)."""
    nxt = np.full(len(req), len(req) + 1, dtype=np.int64)
    seen = {}
    for i in range(len(req) - 1, -1, -1):
        r = int(req[i])
        if r in seen:
            nxt[i] = seen[r]
        seen[r] = i
    cache = set()
    heap = []  # (-next_use, item, version_time)
    cur_next = {}
    hits = tot = 0
    for i, r in enumerate(req):
        r = int(r)
        hit = r in cache
        cur_next[r] = int(nxt[i])
        if not hit:
            if len(cache) >= c:
                while True:
                    neg, victim, _ = heapq.heappop(heap)
                    if victim in cache and cur_next.get(victim, -1) == -neg:
                        break
                cache.discard(victim)
            cache.add(r)
        heapq.heappush(heap, (-int(nxt[i]), r, i))
        if i >= warm:
            hits += hit
            tot += 1
    return hits / tot


def run_static(req, c, warm):
    top = set(range(c))  # items 0..c-1 are most popular
    seg = req[warm:]
    return float(np.mean(seg < c))


def condition(alpha, c, n=10000, t=300000, warm=50000, seed=20261227):
    rng = np.random.default_rng(seed)
    probs = zipf_probs(n, alpha)
    req = rng.choice(n, size=t, p=probs)
    lru, blocks = run_lru(req, c, warm)
    b = np.array(blocks)
    se = b.std(ddof=1) / math.sqrt(len(b)) if len(b) > 1 else float("nan")
    fifo = run_fifo(req, c, warm)
    lfu = run_lfu(req, c, warm, n)
    opt = run_opt(req, c, warm, n)
    static = run_static(req, c, warm)
    print(f"alpha={alpha} C={c} seed={seed} LRU={lru:.5f} blockSE={se:.5f} "
          f"che={che_hit(probs, c):.5f} FIFO={fifo:.5f} LFU={lfu:.5f} "
          f"OPT={opt:.5f} static={static:.5f} static-LRU={static-lru:.5f} "
          f"LFU-LRU={lfu-lru:.5f} OPT-LRU={opt-lru:.5f} LRU-FIFO={lru-fifo:.5f}")
    return lru


def loop_scan(c=100, reps=2000):
    req = np.tile(np.arange(c + 1), reps)
    warm = (c + 1) * 10
    lru, _ = run_lru(req, c, warm)
    fifo = run_fifo(req, c, warm)
    opt = run_opt(req, c, warm, c + 1)
    print(f"loop C={c} cycle={c+1} LRU={lru:.5f} FIFO={fifo:.5f} OPT={opt:.5f}")


def main():
    smoke = "--smoke" in sys.argv
    if smoke:
        condition(1.0, 100, t=30000, warm=5000)
        loop_scan(10, reps=200)
        return
    condition(1.0, 100)
    condition(1.0, 100, seed=777)
    condition(1.0, 1000)
    condition(0.8, 100)
    condition(1.2, 100)
    loop_scan(100)


if __name__ == "__main__":
    main()
