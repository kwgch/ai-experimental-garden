"""Exp054: critical percolation largest-cluster fraction vs system size."""
import random, statistics

class UF:
    def __init__(self, n):
        self.p = list(range(n)); self.sz = [1]*n
    def find(self, x):
        p = self.p
        while p[x] != x:
            p[x] = p[p[x]]; x = p[x]
        return x
    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb: return
        if self.sz[ra] < self.sz[rb]: ra, rb = rb, ra
        self.p[rb] = ra; self.sz[ra] += self.sz[rb]

def site_trial(L, p, rng):
    occ = [rng.random() < p for _ in range(L*L)]
    uf = UF(L*L)
    for r in range(L):
        for c in range(L):
            if not occ[r*L+c]: continue
            if c+1 < L and occ[r*L+c+1]: uf.union(r*L+c, r*L+c+1)
            if r+1 < L and occ[(r+1)*L+c]: uf.union(r*L+c, (r+1)*L+c)
    sizes = {}
    for i, o in enumerate(occ):
        if o:
            root = uf.find(i); sizes[root] = sizes.get(root, 0)+1
    largest = max(sizes.values()) if sizes else 0
    top = {uf.find(c) for c in range(L) if occ[c]}
    span = any(occ[(L-1)*L+c] and uf.find((L-1)*L+c) in top for c in range(L))
    return largest/(L*L), span

def bond_trial(L, p, rng):
    uf = UF(L*L)
    for r in range(L):
        for c in range(L):
            if c+1 < L and rng.random() < p: uf.union(r*L+c, r*L+c+1)
            if r+1 < L and rng.random() < p: uf.union(r*L+c, (r+1)*L+c)
    sizes = {}
    for i in range(L*L):
        root = uf.find(i); sizes[root] = sizes.get(root, 0)+1
    return max(sizes.values())/(L*L)

def summ(name, xs):
    print(f"{name} mean={statistics.mean(xs):.4f} sd={statistics.pstdev(xs):.4f} "
          f"se={statistics.pstdev(xs)/len(xs)**0.5:.4f} trials={len(xs)}")

if __name__ == "__main__":
    pc = 0.592746
    means = {}
    for L, trials, seed in [(32, 3000, 54032), (64, 1500, 54064), (128, 500, 54128)]:
        rng = random.Random(seed)
        fracs, spans = [], 0
        for _ in range(trials):
            f, s = site_trial(L, pc, rng); fracs.append(f); spans += s
        means[L] = statistics.mean(fracs)
        summ(f"site pc L{L} maxfrac", fracs)
        print(f"site pc L{L} span_rate={spans/trials:.4f}")
    print(f"ratio L64/L32={means[64]/means[32]:.4f} L128/L32={means[128]/means[32]:.4f} L128/L64={means[128]/means[64]:.4f}")
    rng = random.Random(54065)
    summ("bond pc0.5 L64 maxfrac", [bond_trial(64, 0.5, rng) for _ in range(1000)])
