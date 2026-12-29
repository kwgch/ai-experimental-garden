#!/usr/bin/env python3
"""exp487: 3D site percolation finite-size scaling (Newman-Ziff) + bond check."""
import random, statistics, sys

PC_SITE = 0.3116
PC_BOND = 0.2488

def neighbors(L):
    N = L * L * L
    nb = [[] for _ in range(N)]
    for z in range(L):
        for y in range(L):
            for x in range(L):
                i = (z * L + y) * L + x
                if x + 1 < L: nb[i].append(i + 1)
                if x > 0: nb[i].append(i - 1)
                if y + 1 < L: nb[i].append(i + L)
                if y > 0: nb[i].append(i - L)
                if z + 1 < L: nb[i].append(i + L * L)
                if z > 0: nb[i].append(i - L * L)
    return nb

def site_trial(L, nb, rng, checkpoints):
    """Return (p_span, {p: (largest_frac, second/largest)})."""
    N = L * L * L
    parent = list(range(N)); size = [1] * N
    active = bytearray(N); touch = bytearray(N)  # bit1 z=0, bit2 z=L-1
    order = list(range(N)); rng.shuffle(order)
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    cps = sorted((int(p * N), p) for p in checkpoints)
    out = {}; p_span = None; ci = 0
    for k, i in enumerate(order, 1):
        active[i] = 1
        z = i // (L * L)
        if z == 0: touch[i] |= 1
        if z == L - 1: touch[i] |= 2
        ri = i
        for j in nb[i]:
            if active[j]:
                rj = find(j); ri = find(ri)
                if rj != ri:
                    if size[ri] < size[rj]: ri, rj = rj, ri
                    parent[rj] = ri; size[ri] += size[rj]; touch[ri] |= touch[rj]
        if p_span is None and touch[find(i)] == 3:
            p_span = k / N
        while ci < len(cps) and k >= cps[ci][0]:
            sizes = sorted((size[r] for r in range(N)
                            if active[r] and parent[r] == r), reverse=True)
            top = sizes[0]; second = sizes[1] if len(sizes) > 1 else 0
            out[cps[ci][1]] = (top / N, second / top if top else 0.0)
            ci += 1
        if p_span is not None and ci >= len(cps):
            break
    return p_span, out

def bond_largest_frac(L, rng, p=PC_BOND):
    N = L * L * L
    edges = []
    for z in range(L):
        for y in range(L):
            for x in range(L):
                i = (z * L + y) * L + x
                if x + 1 < L: edges.append((i, i + 1))
                if y + 1 < L: edges.append((i, i + L))
                if z + 1 < L: edges.append((i, i + L * L))
    rng.shuffle(edges)
    parent = list(range(N)); size = [1] * N
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for a, b in edges[:int(p * len(edges))]:
        ra, rb = find(a), find(b)
        if ra != rb:
            if size[ra] < size[rb]: ra, rb = rb, ra
            parent[rb] = ra; size[ra] += size[rb]
    return max(size[r] for r in range(N) if parent[r] == r) / N

def q(vals, f):
    s = sorted(vals); return s[min(len(s) - 1, int(f * len(s)))]

def main():
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    rng = random.Random(487)
    res = {}
    for L, trials in [(16, 1200), (24, 700), (36, 350)]:
        trials = max(20, int(trials * scale))
        nb = neighbors(L)
        spans, lf_pc, ratio_pc, ratio_40 = [], [], [], []
        for _ in range(trials):
            ps, out = site_trial(L, nb, rng, [PC_SITE, 0.40])
            spans.append(ps); lf_pc.append(out[PC_SITE][0])
            ratio_pc.append(out[PC_SITE][1]); ratio_40.append(out[0.40][1])
        iqr = q(spans, 0.75) - q(spans, 0.25)
        res[L] = dict(span_med=statistics.median(spans), iqr=iqr,
                      lf=statistics.mean(lf_pc), lf_se=statistics.stdev(lf_pc) / trials**0.5,
                      rpc=statistics.mean(ratio_pc), r40=statistics.mean(ratio_40))
        print(f"L={L} trials={trials} span_med={res[L]['span_med']:.4f} "
              f"IQR={iqr:.4f} largest_frac_pc={res[L]['lf']:.4f}(se {res[L]['lf_se']:.4f}) "
              f"second/largest pc={res[L]['rpc']:.3f} p0.40={res[L]['r40']:.4f}", flush=True)
    print(f"IQR ratio 36/16={res[36]['iqr']/res[16]['iqr']:.3f} (nu=0.876 pred 0.396, MF 0.198)")
    print(f"largest ratio 36/16={res[36]['lf']/res[16]['lf']:.3f} (beta/nu pred 0.679)")
    bond = {}
    for L, trials in [(16, 600), (32, 250)]:
        trials = max(20, int(trials * scale))
        vals = [bond_largest_frac(L, rng) for _ in range(trials)]
        bond[L] = statistics.mean(vals)
        print(f"bond L={L} trials={trials} largest_frac_pc={bond[L]:.4f} "
              f"(se {statistics.stdev(vals)/trials**0.5:.4f})", flush=True)
    print(f"bond largest ratio 32/16={bond[32]/bond[16]:.3f} (pred 0.718)")

if __name__ == "__main__":
    main()
