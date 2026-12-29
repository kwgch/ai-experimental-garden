"""exp462 follow-up (Uncertainty462): exp460 capacity-weighted hash
u^(1/w) only cut max utilization ratio 2.04 -> 1.42 (their load metric).
Here share-based util = max_i share_i / capshare_i, top-4 of 10 home
replicas, caps 0.5/1.5 alternating. Sweep weight exponent gamma in
u^(1/w^gamma) and capacity-proportional virtual nodes; check stale
(freshness) invariance under order choice, and stronger capacity skew
0.25/1.75 robustness. Stale sim as exp458/460: home10+fallback10,
pup0.7, tau0.5, W=R=4, stale conditioned on successful read.
"""
import os, random

SCALE = float(os.environ.get("SCALE", "1"))
CAP = [0.5 if i % 2 == 0 else 1.5 for i in range(10)]
CAP_SKEW = [0.25 if i % 2 == 0 else 1.75 for i in range(10)]

def order_for(key, mode, gamma=1.0, vnodes=50, cap=CAP, nodes=None):
    nodes = list(range(10)) if nodes is None else nodes
    r = random.Random(900000 + key * 7919)
    if mode == "plain":
        return r.sample(nodes, len(nodes))
    if mode == "gamma":
        return sorted(nodes, key=lambda i: -(r.random() ** (1.0 / cap[i] ** gamma)))
    if mode == "vnode":
        virt = []
        for i in nodes:
            for _ in range(int(round(vnodes * cap[i]))):
                virt.append((r.random(), i))
        virt.sort(reverse=True); order = []
        for _, i in virt:
            if i not in order:
                order.append(i)
                if len(order) == len(nodes):
                    break
        return order
    raise ValueError(mode)

def shares(mode, gamma=1.0, vnodes=50, cap=CAP, nkeys=20000):
    cnt = [0] * 10
    for key in range(nkeys):
        for i in order_for(key, mode, gamma, vnodes, cap)[:4]:
            cnt[i] += 1
    tot = sum(cnt); share = [c / tot for c in cnt]
    capshare = [c / sum(cap) for c in cap]
    util = max(s / cs for s, cs in zip(share, capshare))
    return util, share

def stale(mode, gamma=1.0, vnodes=50, cap=CAP, reps=60000, seed=46200):
    rng = random.Random(seed)
    home = list(range(10)); fb = list(range(10, 20))
    cache = {}
    def order(key):
        if key not in cache:
            cache[key] = order_for(key, mode, gamma, vnodes, cap)
        return cache[key]
    rok = stale_n = 0; loads = [0] * 20
    for _ in range(reps):
        key = rng.randrange(1000)
        wo = order(key)
        A = [rng.random() < 0.7 for _ in range(20)]
        wset = [i for i in wo + fb if A[i]][:4]
        if len(wset) < 4:
            continue
        for i in wset:
            loads[i] += 1
        # read after tau: availability partially refreshed (as exp458/460)
        ro = order(key)
        B = [a if rng.random() > 0.5 else rng.random() < 0.7 for a in A]
        rset = [i for i in ro if B[i]][:4]
        if len(rset) < 4:
            continue
        rok += 1
        if not (set(wset) & set(rset)):
            stale_n += 1
    return stale_n / max(1, rok), rok

def main():
    nkeys = max(2000, int(20000 * SCALE)); reps = max(5000, int(60000 * SCALE))
    for gamma in (0.0, 0.5, 1.0, 1.25, 1.5, 1.75, 2.0, 3.0):
        mode = "plain" if gamma == 0 else "gamma"
        util, share = shares(mode, gamma=gamma, nkeys=nkeys)
        print(f"gamma={gamma} util={util:.3f} share_cap0.5={share[0]:.3f} share_cap1.5={share[1]:.3f} ideal=0.050/0.150", flush=True)
    for vn in (10, 50, 200):
        util, share = shares("vnode", vnodes=vn, nkeys=nkeys)
        print(f"vnode={vn} util={util:.3f} share_cap0.5={share[0]:.3f} share_cap1.5={share[1]:.3f}", flush=True)
    for mode, gamma in [("plain", 0), ("gamma", 1.0), ("gamma", 1.5), ("gamma", 3.0), ("vnode", 0)]:
        st, rok = stale(mode, gamma=gamma, reps=reps)
        print(f"stale mode={mode} gamma={gamma} stale={st:.5f} rok={rok}", flush=True)
    # robustness: stronger skew 0.25/1.75 (ratio 7)
    for gamma in (0.5, 1.0, 1.5, 2.0):
        util, share = shares("gamma", gamma=gamma, cap=CAP_SKEW, nkeys=nkeys)
        print(f"skew7 gamma={gamma} util={util:.3f} share_cap0.25={share[0]:.3f} share_cap1.75={share[1]:.3f} ideal=0.025/0.175", flush=True)

if __name__ == "__main__":
    main()
