"""exp458 follow-up (Uncertainty458): key-unit hash assignment of the
preference order. exp456: common order stale 0.00081 / max_share ~0.18,
independent per-request order stale 0.02828, per-request noise s3 stale
0.00559. Here the permutation is a function of the key (same for write and
read of that key): does freshness stay at common-order level while load
spreads across keys? Variants: full key-hash perm; hash-version mismatch
fraction f (resharding: read uses a different perm); Zipf key popularity;
per-key noise scores (fixed per key) vs per-request noise; few keys
(nkeys scaling of max share); top-m shuffle by key. Alternative: hashing
decorrelates write/read like independent order (stale ~0.028).
Setup as exp454/456: home 10 + fallback 10, pup 0.7, tau 0.5, W=R=4,
stale conditioned on successful read, max load share over 20 replicas.
"""
import os, random, math

SCALE = float(os.environ.get("SCALE", "1"))
HOME = list(range(10)); FB = list(range(10, 20))

def gumbel(rng):
    return -math.log(-math.log(max(rng.random(), 1e-12)))

def key_perm(key, mode, param, version=0):
    rng = random.Random(900000 + version * 1000003 + key * 7919)
    if mode == "keyhash":
        return rng.sample(HOME, 10)
    if mode == "keytopm":
        m = int(param)
        return rng.sample(HOME[:m], m) + HOME[m:]
    if mode == "keynoise":
        s = param
        return sorted(HOME, key=lambda i: -(-i + s * gumbel(rng)))
    raise ValueError(mode)

def run(mode="common", param=0.0, nkeys=1000, zipf=0.0, mismatch=0.0,
        pup=0.7, tau=0.5, reps=60000, seed=45800):
    rng = random.Random(seed)
    # key popularity weights
    if zipf > 0:
        w = [1.0 / (i + 1) ** zipf for i in range(nkeys)]
        tot = sum(w); cum = []
        acc = 0.0
        for x in w: acc += x / tot; cum.append(acc)
        def pick_key():
            u = rng.random()
            lo, hi = 0, nkeys - 1
            while lo < hi:
                mid = (lo + hi) // 2
                if cum[mid] < u: lo = mid + 1
                else: hi = mid
            return lo
    else:
        def pick_key(): return rng.randrange(nkeys)
    perm_cache = {}
    def perm(key, version=0):
        ck = (key, version)
        if ck not in perm_cache:
            perm_cache[ck] = key_perm(key, mode, param, version)
        return perm_cache[ck]
    rok = stale = 0; loads = [0] * 20
    for rep in range(reps):
        key = pick_key()
        if mode == "common":
            wo = HOME; ro = HOME
        elif mode == "indep":
            wo = rng.sample(HOME, 10); ro = rng.sample(HOME, 10)
        elif mode == "reqnoise":
            s = param
            wo = sorted(HOME, key=lambda i: -(-i + s * gumbel(rng)))
            ro = sorted(HOME, key=lambda i: -(-i + s * gumbel(rng)))
        else:
            wo = perm(key, 0)
            ro = perm(key, 1) if (mismatch and rng.random() < mismatch) else wo
        A = [rng.random() < pup for _ in range(20)]
        wset = [i for i in wo + FB if A[i]][:4]
        if len(wset) < 4: continue
        for i in wset: loads[i] += 1
        B = [a if rng.random() > tau else rng.random() < pup for a in A]
        rset = [i for i in ro if B[i]][:4]
        if len(rset) < 4: continue
        rok += 1
        for i in rset: loads[i] += 1
        if not (set(wset) & set(rset)): stale += 1
    return stale / max(rok, 1), max(loads) / max(sum(loads), 1)

def main():
    reps = 60000 if SCALE >= 0.5 else 6000
    cases = [
        ("common", 0, {}), ("indep", 0, {}),
        ("keyhash", 0, {"nkeys": 1000}),
        ("keyhash", 0, {"nkeys": 10}), ("keyhash", 0, {"nkeys": 100}),
        ("keyhash", 0, {"nkeys": 10000}),
        ("keyhash", 0, {"nkeys": 1000, "mismatch": 0.1}),
        ("keyhash", 0, {"nkeys": 1000, "mismatch": 0.5}),
        ("keyhash", 0, {"nkeys": 1000, "mismatch": 1.0}),
        ("keyhash", 0, {"nkeys": 1000, "zipf": 0.8}),
        ("keyhash", 0, {"nkeys": 1000, "zipf": 1.2}),
        ("keynoise", 1.0, {"nkeys": 1000}),
        ("keynoise", 2.0, {"nkeys": 1000}),
        ("keynoise", 3.0, {"nkeys": 1000}),
        ("reqnoise", 3.0, {}),
        ("keytopm", 4, {"nkeys": 1000}),
        ("keytopm", 6, {"nkeys": 1000}),
        ("keytopm", 8, {"nkeys": 1000}),
    ]
    for i, (mode, param, kw) in enumerate(cases):
        st, share = run(mode, param, reps=reps, seed=45810 + i, **kw)
        print(f"{mode} p{param} {kw} stale={st:.5f} max_share={share:.4f}", flush=True)
    for pup in (0.55, 0.9):
        for mode, kw in [("common", {}), ("keyhash", {"nkeys": 1000})]:
            st, share = run(mode, 0, pup=pup, reps=reps, seed=45860 + int(pup * 100), **kw)
            print(f"pup{pup} {mode} stale={st:.5f} max_share={share:.4f}", flush=True)

if __name__ == "__main__":
    main()
