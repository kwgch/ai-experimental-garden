"""Exp240 (Uncertainty239): cache policies when popularity reshuffles.
Zipf alpha=1, N=10000, C=100; rank->item permutation redrawn every S requests.
LRU vs LFU vs LFU-aging (counts halved every 10000) vs OPT."""
import heapq
import importlib.util
import sys

import numpy as np

spec = importlib.util.spec_from_file_location(
    "exp237", "/home/hatch/workspace/experimental-garden/experiments/exp237_cache_policies.py")
exp237 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exp237)


def make_stream(n=10000, t=400000, shuffle_every=None, seed=20261227):
    rng = np.random.default_rng(seed)
    probs = exp237.zipf_probs(n, 1.0)
    ranks = rng.choice(n, size=t, p=probs)
    req = np.empty(t, dtype=np.int64)
    seg = shuffle_every or t
    for start in range(0, t, seg):
        perm = rng.permutation(n) if shuffle_every else np.arange(n)
        req[start:start + seg] = perm[ranks[start:start + seg]]
    return req


def run_lfu_aging(req, c, warm, n, halve_every=10000):
    counts = np.zeros(n, dtype=float)
    last = np.full(n, -1, dtype=np.int64)
    cache = set()
    heap = []
    hits = tot = 0
    for i, r in enumerate(req):
        if i and i % halve_every == 0:
            counts *= 0.5
            heap = [(float(counts[x]), int(last[x]), x) for x in cache]
            heapq.heapify(heap)
        r = int(r)
        hit = r in cache
        counts[r] += 1
        last[r] = i
        if hit:
            heapq.heappush(heap, (float(counts[r]), i, r))
        else:
            if len(cache) >= c:
                while True:
                    cnt, la, victim = heapq.heappop(heap)
                    if victim in cache and counts[victim] == cnt and last[victim] == la:
                        break
                cache.discard(victim)
            cache.add(r)
            heapq.heappush(heap, (float(counts[r]), i, r))
        if i >= warm:
            hits += hit
            tot += 1
    return hits / tot


def condition(shuffle_every, seed=20261227, t=400000, warm=50000):
    req = make_stream(t=t, shuffle_every=shuffle_every, seed=seed)
    lru, blocks = exp237.run_lru(req, 100, warm)
    lfu = exp237.run_lfu(req, 100, warm, 10000)
    aging = run_lfu_aging(req, 100, warm, 10000)
    opt = exp237.run_opt(req, 100, warm, 10000)
    b = np.array(blocks)
    print(f"shuffle={shuffle_every} seed={seed} LRU={lru:.5f} "
          f"(blockSE={b.std(ddof=1)/np.sqrt(len(b)):.5f}) LFU={lfu:.5f} "
          f"LFUaging={aging:.5f} OPT={opt:.5f} LFU-LRU={lfu-lru:.5f} "
          f"aging-LFU={aging-lfu:.5f} OPT-LRU={opt-lru:.5f}")
    return lru, lfu, aging, opt


def main():
    if "--smoke" in sys.argv:
        condition(2000, t=20000, warm=2000)
        return
    condition(None)            # stationary control
    condition(20000)           # fast reshuffle
    condition(20000, seed=777)  # alt seed
    condition(200000)          # slow reshuffle robustness
    condition(5000)            # very fast, exploratory


if __name__ == "__main__":
    main()
