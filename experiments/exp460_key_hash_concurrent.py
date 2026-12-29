"""exp460 follow-up (Uncertainty460): key-hash order under concurrent
writes, unequal replica capacity, replica removal, and reconfiguration
cost. exp458: keyhash stale 0.00057 / max_share 0.1019 (freshness and
load spread both). Here: two concurrent writes of same key (stale = read
misses the latest write's set); capacity 0.5 vs 1.5 replicas with plain
vs capacity-weighted hash (Efraimidis-Spirakis u^(1/w) per key);
permanent removal of 2 home replicas; Zipf popularity + concurrent
writes; top-4 set change fraction when adding a replica, rendezvous
(HRW) hashing vs full reshuffle. Setup as exp458: home 10 + fallback 10,
pup 0.7, tau 0.5, W=R=4, stale conditioned on successful read.
"""
import os, random, math

SCALE = float(os.environ.get("SCALE", "1"))
HOME = list(range(10)); FB = list(range(10, 20))
CAP = [0.5 if i % 2 == 0 else 1.5 for i in range(10)]  # home capacities

def perm_for(key, mode, nodes=HOME, version=0):
    rng = random.Random(900000 + version * 1000003 + key * 7919)
    if mode == "keyhash":
        return rng.sample(nodes, len(nodes))
    if mode == "weighted":
        return sorted(nodes, key=lambda i: -(rng.random() ** (1.0 / CAP[i])))
    if mode == "hrw":
        return sorted(nodes, key=lambda i: -random.Random(
            700000 + key * 104729 + i * 1299709).random())
    raise ValueError(mode)

def run(mode="keyhash", nkeys=1000, zipf=0.0, pup=0.7, tau=0.5,
        concurrent=False, removed=(), reps=60000, seed=46000):
    rng = random.Random(seed)
    home = [i for i in HOME if i not in removed]
    if zipf > 0:
        w = [1.0 / (i + 1) ** zipf for i in range(nkeys)]
        tot = sum(w); cum = []; acc = 0.0
        for x in w:
            acc += x / tot; cum.append(acc)
        def pick_key():
            u = rng.random(); lo, hi = 0, nkeys - 1
            while lo < hi:
                mid = (lo + hi) // 2
                if cum[mid] < u: lo = mid + 1
                else: hi = mid
            return lo
    else:
        def pick_key(): return rng.randrange(nkeys)
    cache = {}
    def order(key):
        if mode == "common":
            return home
        if key not in cache:
            cache[key] = perm_for(key, mode, home)
        return cache[key]
    rok = stale = 0; loads = [0] * 20
    for rep in range(reps):
        key = pick_key()
        wo = rng.sample(home, len(home)) if mode == "indep" else order(key)
        A = [rng.random() < pup for _ in range(20)]
        wset = [i for i in wo + FB if A[i]][:4]
        if len(wset) < 4: continue
        for i in wset: loads[i] += 1
        if concurrent:
            # second write, availability partially refreshed, same key order
            A2 = [a if rng.random() > tau else rng.random() < pup for a in A]
            wo2 = rng.sample(home, len(home)) if mode == "indep" else wo
            wset = [i for i in wo2 + FB if A2[i]][:4]
            if len(wset) < 4: continue
            for i in wset: loads[i] += 1
            A = A2
        B = [a if rng.random() > tau else rng.random() < pup for a in A]
        ro = rng.sample(home, len(home)) if mode == "indep" else wo
        rset = [i for i in ro if B[i]][:4]
        if len(rset) < 4: continue
        rok += 1
        for i in rset: loads[i] += 1
        if not (set(wset) & set(rset)): stale += 1
    tot = max(sum(loads), 1)
    share = max(loads) / tot
    # max utilization ratio over home replicas: load share / capacity share
    cap_tot = sum(CAP[i] for i in home)
    util = max((loads[i] / tot) / (CAP[i] / cap_tot) for i in home)
    return stale / max(rok, 1), share, util

def top4_change(mode, nkeys=5000):
    changed = 0
    for key in range(nkeys):
        before = set(perm_for(key, "keyhash" if mode == "reshuffle" else mode, HOME)[:4])
        if mode == "reshuffle":
            after = set(perm_for(key, "keyhash", HOME + [20], version=1)[:4])
        else:
            after = set(perm_for(key, mode, HOME + [20])[:4])
        if before != after: changed += 1
    return changed / nkeys

def main():
    reps = 60000 if SCALE >= 0.5 else 6000
    cases = [
        ("concurrent common", dict(mode="common", concurrent=True)),
        ("concurrent keyhash", dict(mode="keyhash", concurrent=True)),
        ("concurrent indep", dict(mode="indep", concurrent=True)),
        ("capacity keyhash", dict(mode="keyhash")),
        ("capacity weighted", dict(mode="weighted")),
        ("removed2 keyhash", dict(mode="keyhash", removed=(0, 1))),
        ("zipf1.2 concurrent keyhash", dict(mode="keyhash", zipf=1.2, concurrent=True)),
        ("pup0.55 concurrent common", dict(mode="common", pup=0.55, concurrent=True)),
        ("pup0.55 concurrent keyhash", dict(mode="keyhash", pup=0.55, concurrent=True)),
    ]
    for i, (name, kw) in enumerate(cases):
        st, share, util = run(reps=reps, seed=46010 + i, **kw)
        print(f"{name} stale={st:.5f} max_share={share:.4f} max_util={util:.3f}", flush=True)
    for mode in ("hrw", "reshuffle"):
        print(f"top4_change {mode}={top4_change(mode):.3f}", flush=True)

if __name__ == "__main__":
    main()
