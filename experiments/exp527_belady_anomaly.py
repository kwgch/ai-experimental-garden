#!/usr/bin/env python3
"""exp527: Belady anomaly -- more frames, more FIFO faults?

Classic string, iid uniform traces (stationary hit rate = k/A by symmetry),
shuffled classic multiset (order vs counts), Zipf IRM robustness vs static
top-k. Alternative mechanism: anomaly is an artefact of crafted order only,
or of count composition only. LRU (stack property) and OPT must be monotone.
"""
import bisect
import random
import statistics

CLASSIC = [1, 2, 3, 4, 1, 2, 5, 1, 2, 3, 4, 5]


def fifo_faults(s, k):
    cache, faults = [], 0
    for x in s:
        if x not in cache:
            faults += 1
            if len(cache) == k:
                cache.pop(0)
            cache.append(x)
    return faults


def lru_faults(s, k):
    cache, faults = [], 0
    for x in s:
        if x in cache:
            cache.remove(x)
            cache.append(x)
        else:
            faults += 1
            if len(cache) == k:
                cache.pop(0)
            cache.append(x)
    return faults


def opt_faults(s, k):
    nxt = [10 ** 9] * len(s)
    last = {}
    for i in range(len(s) - 1, -1, -1):
        if s[i] in last:
            nxt[i] = last[s[i]]
        last[s[i]] = i
    cache, faults = {}, 0  # page -> next use index
    for i, x in enumerate(s):
        if x in cache:
            cache[x] = nxt[i]
        else:
            faults += 1
            if len(cache) == k:
                del cache[max(cache, key=cache.get)]
            cache[x] = nxt[i]
    return faults


def static_hit(alpha, A, k):
    w = [1.0 / (i + 1) ** alpha for i in range(A)]
    return sum(w[:k]) / sum(w)


def main():
    print("classic k fifo lru opt")
    for k in range(1, 7):
        print(k, fifo_faults(CLASSIC, k), lru_faults(CLASSIC, k),
              opt_faults(CLASSIC, k))

    rng = random.Random(527)
    # iid uniform A=6 L=60
    diffs, viol = [], 0
    for _ in range(4000):
        s = [rng.randrange(6) for _ in range(60)]
        diffs.append(fifo_faults(s, 4) - fifo_faults(s, 3))
        if lru_faults(s, 4) > lru_faults(s, 3) or opt_faults(s, 4) > opt_faults(s, 3):
            viol += 1
    sd = statistics.pstdev(diffs)
    print(f"iid uniform A6 L60: mean_diff={statistics.mean(diffs):.4f} "
          f"se={sd / len(diffs) ** 0.5:.4f} sd={sd:.3f} "
          f"median_diff={statistics.median(diffs)} "
          f"anomaly_rate={sum(d > 0 for d in diffs) / len(diffs):.5f} "
          f"lru_opt_violations={viol}")

    # shuffled classic multiset
    base = CLASSIC[:]
    anom, viol2 = 0, 0
    for _ in range(20000):
        rng.shuffle(base)
        if fifo_faults(base, 4) > fifo_faults(base, 3):
            anom += 1
        if lru_faults(base, 4) > lru_faults(base, 3) or opt_faults(base, 4) > opt_faults(base, 3):
            viol2 += 1
    print(f"shuffled classic multiset: anomaly_rate={anom / 20000:.5f} "
          f"se={(anom / 20000 * (1 - anom / 20000) / 20000) ** 0.5:.5f} "
          f"lru_opt_violations={viol2}")

    # Zipf IRM robustness
    A, alpha, L, reps = 20, 1.0, 2000, 200
    w = [1.0 / (i + 1) ** alpha for i in range(A)]
    tot = sum(w)
    cum, acc = [], 0.0
    for x in w:
        acc += x / tot
        cum.append(acc)
    hits = {"fifo3": [], "lru3": [], "opt3": [], "fifo4": []}
    for _ in range(reps):
        s = [bisect.bisect_left(cum, rng.random()) for _ in range(L)]
        hits["fifo3"].append(1 - fifo_faults(s, 3) / L)
        hits["fifo4"].append(1 - fifo_faults(s, 4) / L)
        hits["lru3"].append(1 - lru_faults(s, 3) / L)
        hits["opt3"].append(1 - opt_faults(s, 3) / L)
    print(f"zipf A20 alpha1 L2000 static3={static_hit(alpha, A, 3):.4f} "
          f"static4={static_hit(alpha, A, 4):.4f}")
    for name, v in hits.items():
        print(f"  {name} hit mean={statistics.mean(v):.4f} "
              f"se={statistics.pstdev(v) / reps ** 0.5:.4f} "
              f"median={statistics.median(v):.4f}")


if __name__ == "__main__":
    main()
