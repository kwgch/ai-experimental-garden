"""exp207: Barabasi-Albert preferential attachment degree tail.
Centre check: n nodes, ~m*n edges, mean degree ~2m; max degree is a heavy
extreme, summarised by median across seeds (not mean). Fractions are means.
Alternative mechanism: attachment rule does not matter (uniform attachment
gives same tail) -- tested directly.
"""
import sys
import numpy as np

def ba_degrees(n, m, rng, preferential=True):
    # start with m+1 clique-ish seed: complete graph on m+1 nodes if m>=1
    deg = np.zeros(n, dtype=np.int64)
    adj = [set() for _ in range(n)]
    seed = m + 1
    for i in range(seed):
        for j in range(i + 1, seed):
            adj[i].add(j); adj[j].add(i); deg[i] += 1; deg[j] += 1
    stubs = []
    for i in range(seed):
        stubs.extend([i] * int(deg[i]))
    for v in range(seed, n):
        targets = set()
        while len(targets) < m:
            if preferential:
                t = stubs[rng.integers(len(stubs))]
            else:
                t = int(rng.integers(v))
            if t != v:
                targets.add(int(t))
        for t in targets:
            adj[v].add(t); adj[t].add(v); deg[v] += 1; deg[t] += 1
            stubs.append(t); stubs.append(v)
    return deg, adj

def clustering(adj, deg):
    vals = []
    for v, nb in enumerate(adj):
        k = len(nb)
        if k < 2:
            vals.append(0.0); continue
        nb = list(nb); links = 0
        s = set(nb)
        for u in nb:
            links += len(adj[u] & s)
        vals.append(links / (k * (k - 1)))
    return float(np.mean(vals))

def run(n, m, seeds, preferential=True, seed0=0, want_clust=False):
    maxs, f_eq_m, f10, f50, cl = [], [], [], [], []
    for s in range(seeds):
        rng = np.random.default_rng(seed0 + s)
        deg, adj = ba_degrees(n, m, rng, preferential)
        maxs.append(deg.max()); f_eq_m.append(np.mean(deg == m))
        f10.append(np.mean(deg >= 10)); f50.append(np.mean(deg >= 50))
        if want_clust and s < 5:
            cl.append(clustering(adj, deg))
    return dict(max_med=float(np.median(maxs)), max_mean=float(np.mean(maxs)),
                maxs=maxs, f_eq_m=float(np.mean(f_eq_m)),
                f_eq_m_se=float(np.std(f_eq_m) / np.sqrt(seeds)),
                f10=float(np.mean(f10)), f50=float(np.mean(f50)),
                clust=float(np.mean(cl)) if cl else None)

def main():
    scale = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    n_big, n_small, seeds = 20000 // scale, 2000 // scale, max(4, 40 // scale)
    r = run(n_big, 2, seeds, True, 1000, want_clust=True)
    print(f"BA m=2 n={n_big} seeds={seeds}: f_deg2={r['f_eq_m']:.4f}(se{r['f_eq_m_se']:.4f}) "
          f"P(k>=10)={r['f10']:.4f} P(k>=50)={r['f50']:.5f} max_med={r['max_med']:.0f} "
          f"max_mean={r['max_mean']:.1f} clust={r['clust']:.5f}", flush=True)
    r2 = run(n_small, 2, seeds, True, 2000)
    print(f"BA m=2 n={n_small}: f_deg2={r2['f_eq_m']:.4f} max_med={r2['max_med']:.0f} "
          f"ratio_max_med={r['max_med']/r2['max_med']:.3f}", flush=True)
    ru = run(n_big, 2, seeds, False, 3000)
    print(f"UNIFORM m=2 n={n_big}: f_deg2={ru['f_eq_m']:.4f} P(k>=10)={ru['f10']:.5f} "
          f"max_med={ru['max_med']:.0f} max_mean={ru['max_mean']:.1f}", flush=True)
    r1 = run(n_big, 1, seeds, True, 4000)
    print(f"BA m=1 n={n_big}: f_deg1={r1['f_eq_m']:.4f} P(k>=10)={r1['f10']:.4f} "
          f"max_med={r1['max_med']:.0f}", flush=True)
    # exact asymptotic tail sums for comparison
    for k in (10, 50):
        tail = sum(12.0 / (j * (j + 1) * (j + 2)) for j in range(k, 100000))
        print(f"exact BA m=2 tail P(k>={k})={tail:.5f}", flush=True)

if __name__ == "__main__":
    main()
