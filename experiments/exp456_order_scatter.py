"""exp456 (Uncertainty456): scattering the first-alive preference order --
how does the hidden quorum (exp454) collapse, and what is the freshness /
load exchange curve? Home set (10) always precedes fallback (10); only the
order inside home varies: common / independent / rotation by coordinator /
random order per coordinator (averaged over order sets) / epsilon-greedy /
top-m shuffle / rank+noise scores. Alternative: scattering only spreads
load, freshness unchanged. Stale conditioned on successful read; max load
share over all replicas reported with it."""
import os, random, math

SCALE = float(os.environ.get("SCALE", "1"))
HOME = list(range(10))
FB = list(range(10, 20))

def gumbel(rng):
    u = max(rng.random(), 1e-12)
    return -math.log(-math.log(u))

def run(mode="common", K=1, pup=0.7, tau=0.5, reps=60000, seed=45600):
    rng = random.Random(seed)
    rok = stale = 0
    loads = {}  # segment -> load counts (Krand: per order set)
    def seg_load(rep):
        seg = (rep * 10) // max(reps, 1) % 10 if mode == 'Krand' else 0
        return loads.setdefault(seg, [0] * 20)
    # random coordinator orders: average over 10 order sets
    sets = []
    if mode == "Krand":
        for s in range(10):
            orders = []
            for c in range(K):
                h = HOME[:]
                random.Random(70000 + s * 1000 + c).shuffle(h)
                orders.append(h)
            sets.append(orders)

    def home_order(is_write, rep):
        if mode == "common":
            return HOME
        if mode == "indep":
            return rng.sample(HOME, 10)
        if mode == "Krot":
            coord = rng.randrange(K)
            off = (coord * 10 // K) % 10
            return HOME[off:] + HOME[:off]
        if mode == "Krand":
            orders = sets[(rep * 10) // max(reps, 1) % 10]
            return orders[rng.randrange(K)]
        if mode == "eps":
            return HOME if rng.random() > K else rng.sample(HOME, 10)
        if mode == "topm":
            m = int(K)
            return rng.sample(HOME[:m], m) + HOME[m:]
        if mode == "noise":
            s = K
            return sorted(HOME, key=lambda i: -(-i + s * gumbel(rng)))
        raise ValueError(mode)

    for rep in range(reps):
        A = [rng.random() < pup for _ in range(20)]
        wo = home_order(True, rep) + FB
        w = [i for i in wo if A[i]][:4]
        if len(w) < 4:
            continue
        ld = seg_load(rep)
        for i in w:
            ld[i] += 1
        B = [a if rng.random() > tau else rng.random() < pup for a in A]
        ro = home_order(False, rep)
        r = [i for i in ro if B[i]][:4]
        if len(r) < 4:
            continue
        rok += 1
        for i in r:
            ld[i] += 1
        if not (set(w) & set(r)):
            stale += 1
    shares = [max(v) / max(sum(v), 1) for v in loads.values()]
    return stale / max(rok, 1), sum(shares) / max(len(shares), 1)

def main():
    reps = 60000 if SCALE >= 0.5 else 6000
    cases = [("common", 1), ("indep", 1),
             ("Krot", 2), ("Krot", 5), ("Krot", 10),
             ("Krand", 2), ("Krand", 5), ("Krand", 20),
             ("eps", 0.05), ("eps", 0.1), ("eps", 0.25), ("eps", 0.5),
             ("topm", 2), ("topm", 4), ("topm", 6), ("topm", 8),
             ("noise", 0.5), ("noise", 1.0), ("noise", 2.0), ("noise", 3.0)]
    for i, (mode, K) in enumerate(cases):
        st, share = run(mode, K, reps=reps, seed=45610 + i)
        print(f"{mode} K{K} stale={st:.5f} max_share={share:.4f}", flush=True)
    for tau in (0.0, 1.0):
        for mode in ("common", "indep"):
            st, share = run(mode, 1, tau=tau, reps=reps, seed=45640 + int(tau * 10))
            print(f"tau{tau} {mode} stale={st:.5f} max_share={share:.4f}", flush=True)
    for pup in (0.55, 0.9):
        for mode in ("common", "indep"):
            st, share = run(mode, 1, pup=pup, reps=reps, seed=45650 + int(pup * 100))
            print(f"pup{pup} {mode} stale={st:.5f} max_share={share:.4f}", flush=True)

if __name__ == "__main__":
    main()
