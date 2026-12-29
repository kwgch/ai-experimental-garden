"""exp457 transfer A (Evolution 14, motif A measurement/definition):
ER/BA/WS/RGG/SBM variants (mean degree ~6) ranked by distance to a hybrid
Holme-Kim-like target under 4 metrics: degree KS, mean clustering diff,
spectral moments (tr A^3, tr A^4), motif counts (triangles, 4-cycles).
Transfer bet from exp004/009/021/302: metric rankings disagree (mean pairwise
Spearman <=0.3), argmin differs by metric, but degree-preserving rewired
versions (degree sequence fixed stratum, exp009 type) recover correlation.
Alternative: one model (BA, target's family) wins every metric.
Robustness: n=300/1200; pure in-family targets (BA, RGG); transitivity vs
mean-C definition variant. Noise: per-seed rank stability per metric.
"""
import os, random, math
from collections import defaultdict

SCALE = float(os.environ.get("SCALE", "1"))

def add(adj, u, v):
    if u != v and v not in adj[u]:
        adj[u].add(v); adj[v].add(u)

def gen_er(n, rng, k=6.0):
    adj = [set() for _ in range(n)]; p = k / (n - 1)
    for u in range(n):
        for v in range(u + 1, n):
            if rng.random() < p: add(adj, u, v)
    return adj

def gen_ba(n, rng, m=3, pt=0.0):
    adj = [set() for _ in range(n)]
    for u in range(m + 1):
        for v in range(u + 1, m + 1): add(adj, u, v)
    repeated = []
    for u in range(m + 1): repeated += [u] * len(adj[u])
    for new in range(m + 1, n):
        targets = set()
        while len(targets) < m:
            if pt and targets and rng.random() < pt:
                prev = rng.choice(tuple(targets))
                cand = [x for x in adj[prev] if x != new and x not in targets]
                if cand:
                    targets.add(rng.choice(cand)); continue
            targets.add(rng.choice(repeated))
        for t in targets: add(adj, new, t)
        repeated += [new] * m
        for t in targets: repeated.append(t)
    return adj

def gen_ws(n, rng, beta, k=6):
    adj = [set() for _ in range(n)]
    half = k // 2
    for u in range(n):
        for d in range(1, half + 1):
            v = (u + d) % n
            if rng.random() < beta:
                w = rng.randrange(n)
                tries = 0
                while (w == u or w in adj[u]) and tries < 20:
                    w = rng.randrange(n); tries += 1
                add(adj, u, w)
            else:
                add(adj, u, v)
    return adj

def gen_rgg(n, rng, k=6.0):
    adj = [set() for _ in range(n)]
    pts = [(rng.random(), rng.random()) for _ in range(n)]
    r = math.sqrt(k / (math.pi * n)); r2 = r * r
    for u in range(n):
        xu, yu = pts[u]
        for v in range(u + 1, n):
            dx = abs(xu - pts[v][0]); dx = min(dx, 1 - dx)
            dy = abs(yu - pts[v][1]); dy = min(dy, 1 - dy)
            if dx * dx + dy * dy < r2: add(adj, u, v)
    return adj

def gen_sbm(n, rng, ratio, k=6.0, blocks=3):
    adj = [set() for _ in range(n)]
    bs = n // blocks
    # (bs-1)*pin + (n-bs)*pout = k, pin = ratio*pout
    pout = k / ((bs - 1) * ratio + (n - bs)); pin = ratio * pout
    for u in range(n):
        for v in range(u + 1, n):
            p = pin if u // bs == v // bs else pout
            if rng.random() < p: add(adj, u, v)
    return adj

def gen(name, n, rng):
    if name == "ER": return gen_er(n, rng)
    if name == "BA": return gen_ba(n, rng, 3, 0.0)
    if name == "HK": return gen_ba(n, rng, 3, 0.5)
    if name.startswith("WS"): return gen_ws(n, rng, float(name[2:]))
    if name == "RGG": return gen_rgg(n, rng)
    if name.startswith("SBM"): return gen_sbm(n, rng, float(name[3:]))
    raise ValueError(name)

VARIANTS = ["ER", "BA", "WS0.01", "WS0.1", "WS0.5", "RGG", "SBM3", "SBM10", "SBM30"]

def metrics(adj):
    n = len(adj); deg = [len(a) for a in adj]
    edges = [(u, v) for u in range(n) for v in adj[u] if u < v]
    tri_edge = sum(len(adj[u] & adj[v]) for u, v in edges)
    triangles = tri_edge // 3
    # wedges per pair -> common neighbours -> 4-cycles and tr A^4
    common = defaultdict(int)
    for c in range(n):
        nb = sorted(adj[c])
        for i in range(len(nb)):
            ci = common
            for j in range(i + 1, len(nb)):
                ci[(nb[i], nb[j])] += 1
    c4 = sum(c * (c - 1) // 2 for c in common.values()) // 2
    tr_a4 = sum(d * d for d in deg) + 2 * sum(c * c for c in common.values())
    cs = []
    for u in range(n):
        nb = list(adj[u]); d = len(nb)
        if d < 2: cs.append(0.0); continue
        links = sum(1 for i in range(d) for j in range(i + 1, d) if nb[j] in adj[nb[i]])
        cs.append(2 * links / (d * (d - 1)))
    wedges = sum(d * (d - 1) // 2 for d in deg)
    return {
        "deg_sorted": sorted(deg), "mean_deg": sum(deg) / n,
        "mean_c": sum(cs) / n,
        "transitivity": (3 * triangles / wedges) if wedges else 0.0,
        "tri_per_node": triangles / n, "c4_per_node": c4 / n,
        "tr_a3_per_node": 6 * triangles / n, "tr_a4_per_node": tr_a4 / n,
        "max_deg": max(deg),
    }

def ks_deg(a_sorted, b_sorted):
    # two-sample KS on sorted degree lists (same n in our use; general merge)
    i = j = 0; na, nb = len(a_sorted), len(b_sorted); d = 0.0
    while i < na or j < nb:
        x = min(a_sorted[i] if i < na else 10**9, b_sorted[j] if j < nb else 10**9)
        while i < na and a_sorted[i] <= x: i += 1
        while j < nb and b_sorted[j] <= x: j += 1
        d = max(d, abs(i / na - j / nb))
    return d

def distances(m, t):
    eps = 1e-9
    return {
        "degdist": ks_deg(m["deg_sorted"], t["deg_sorted"]),
        "clustering": abs(m["mean_c"] - t["mean_c"]),
        "transitivity": abs(m["transitivity"] - t["transitivity"]),
        "spectral": abs(math.log((m["tr_a3_per_node"] + eps) / (t["tr_a3_per_node"] + eps)))
                    + abs(math.log(m["tr_a4_per_node"] / t["tr_a4_per_node"])),
        "motif": abs(math.log((m["tri_per_node"] + eps) / (t["tri_per_node"] + eps)))
                 + abs(math.log((m["c4_per_node"] + eps) / (t["c4_per_node"] + eps))),
    }

def ranks(vals):
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    r = [0.0] * len(vals); i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]: j += 1
        avg = (i + j) / 2 + 1
        for t in range(i, j + 1): r[order[t]] = avg
        i = j + 1
    return r

def spearman(a, b):
    ra, rb = ranks(a), ranks(b); n = len(a)
    ma, mb = sum(ra) / n, sum(rb) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va = math.sqrt(sum((x - ma) ** 2 for x in ra)); vb = math.sqrt(sum((y - mb) ** 2 for y in rb))
    return cov / (va * vb) if va and vb else 0.0

def rewire(adj, rng, swaps_per_edge=10):
    n = len(adj); adj = [set(a) for a in adj]
    edges = [(u, v) for u in range(n) for v in adj[u] if u < v]
    E = len(edges)
    for _ in range(swaps_per_edge * E):
        i, j = rng.randrange(E), rng.randrange(E)
        a, b = edges[i]; c, d = edges[j]
        if len({a, b, c, d}) < 4: continue
        if rng.random() < 0.5: c, d = d, c
        if d in adj[a] or b in adj[c]: continue
        adj[a].discard(b); adj[b].discard(a); adj[c].discard(d); adj[d].discard(c)
        adj[a].add(d); adj[d].add(a); adj[c].add(b); adj[b].add(c)
        edges[i] = (min(a, d), max(a, d)); edges[j] = (min(c, b), max(c, b))
    return adj

METRIC4 = ["degdist", "clustering", "spectral", "motif"]

def run_block(n, seeds, target_name, seed0, rewired=False, label=""):
    # target mean metrics (degree list: use first seed's sorted degrees pooled approx via mean CDF -> use seed0)
    t_ms = [metrics(gen(target_name, n, random.Random(seed0 + s))) for s in range(seeds)]
    t_mean = {k: sum(m[k] for m in t_ms) / seeds for k in t_ms[0] if k != "deg_sorted"}
    t_mean["deg_sorted"] = t_ms[0]["deg_sorted"]
    per_variant = {}   # name -> list of distance dicts per seed
    raw = {}
    for vi, name in enumerate(VARIANTS):
        ds, ms = [], []
        for s in range(seeds):
            rng = random.Random(seed0 + 10000 + vi * 1000 + s)
            adj = gen(name, n, rng)
            if rewired: adj = rewire(adj, rng)
            m = metrics(adj); ms.append(m); ds.append(distances(m, t_mean))
        per_variant[name] = ds; raw[name] = ms
    mean_dist = {name: {k: sum(d[k] for d in per_variant[name]) / seeds for k in per_variant[name][0]}
                 for name in VARIANTS}
    print(f"[{label}] n={n} seeds={seeds} target={target_name} rewired={rewired} "
          f"target mean_deg={t_mean['mean_deg']:.2f} mean_c={t_mean['mean_c']:.3f} "
          f"tri/n={t_mean['tri_per_node']:.3f} c4/n={t_mean['c4_per_node']:.3f} maxdeg={t_mean['max_deg']:.0f}", flush=True)
    rank_by_metric = {}
    for k in METRIC4 + ["transitivity"]:
        vals = [mean_dist[name][k] for name in VARIANTS]
        rank_by_metric[k] = vals
        order = [VARIANTS[i] for i in sorted(range(len(VARIANTS)), key=lambda i: vals[i])]
        print(f"  {k}: best={order[0]} order={'>'.join(order)}", flush=True)
    pairs = []
    for i in range(len(METRIC4)):
        for j in range(i + 1, len(METRIC4)):
            rho = spearman(rank_by_metric[METRIC4[i]], rank_by_metric[METRIC4[j]])
            pairs.append(rho)
            print(f"  rho {METRIC4[i]}-{METRIC4[j]} = {rho:.3f}", flush=True)
    print(f"  mean_pairwise_rho4 = {sum(pairs)/len(pairs):.3f} min={min(pairs):.3f}", flush=True)
    print(f"  rho clustering-transitivity = {spearman(rank_by_metric['clustering'], rank_by_metric['transitivity']):.3f}", flush=True)
    # seed stability: per-seed ranking vs mean ranking, per metric
    for k in METRIC4:
        rhos = []
        for s in range(seeds):
            vals = [per_variant[name][s][k] for name in VARIANTS]
            rhos.append(spearman(vals, rank_by_metric[k]))
        print(f"  seed_stability {k} mean_rho={sum(rhos)/len(rhos):.3f} min={min(rhos):.3f}", flush=True)
    for name in VARIANTS:
        ms = raw[name]
        print(f"  raw {name}: deg={sum(m['mean_deg'] for m in ms)/seeds:.2f} "
              f"C={sum(m['mean_c'] for m in ms)/seeds:.3f} tri/n={sum(m['tri_per_node'] for m in ms)/seeds:.3f} "
              f"c4/n={sum(m['c4_per_node'] for m in ms)/seeds:.3f} maxdeg={sum(m['max_deg'] for m in ms)/seeds:.0f}", flush=True)
    return sum(pairs) / len(pairs)

def main():
    if SCALE < 0.5:
        run_block(300, 4, "HK", 45700, label="smoke")
        return
    run_block(600, 16, "HK", 45700, label="main")
    run_block(600, 16, "HK", 45700, rewired=True, label="degree-fixed")
    run_block(300, 8, "HK", 45800, label="n300")
    run_block(1200, 8, "HK", 45900, label="n1200")
    run_block(600, 12, "BA", 46000, label="target-BA")
    run_block(600, 12, "RGG", 46100, label="target-RGG")

if __name__ == "__main__":
    main()
