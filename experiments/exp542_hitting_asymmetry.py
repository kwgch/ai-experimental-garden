#!/usr/bin/env python3
"""Follow-up: hitting-time direction asymmetry (motif K) and commute=2mR.

Exact hitting times via L h = deg (target grounded), since for random walk
deg_i h_i - sum_j h_j = deg_i. Monte Carlo robustness on star/cycle with
mean and median (heavy tail: mean is the fragile summary).
"""
import numpy as np
from exp541_effective_resistance import complete, cycle, path, grid


def hitting(n, edges, a, b):
    if a == b:
        return 0.0
    L = np.zeros((n, n)); deg = np.zeros(n)
    for u, v in edges:
        L[u, u] += 1; L[v, v] += 1; L[u, v] -= 1; L[v, u] -= 1
        deg[u] += 1; deg[v] += 1
    keep = [i for i in range(n) if i != b]
    x = np.linalg.solve(L[np.ix_(keep, keep)], deg[keep])
    return float(x[keep.index(a)])


def star(n): return [(0, i) for i in range(1, n)]


def lollipop(k=20, plen=20):
    # clique 0..k-1, path k..k+plen-1 attached at clique node 0 -> k
    return complete(k) + [(0, k)] + [(k + i, k + i + 1) for i in range(plen - 1)], k + plen


def mc_hitting(adj, a, b, reps, rng):
    out = []
    for _ in range(reps):
        x, t = a, 0
        while x != b:
            x = adj[x][rng.integers(len(adj[x]))]; t += 1
        out.append(t)
    return np.array(out, dtype=float)


def main():
    h_star_fwd = hitting(101, star(101), 0, 1)
    h_star_rev = hitting(101, star(101), 1, 0)
    print(f"star101 center->leaf H={h_star_fwd:.4f} leaf->center H={h_star_rev:.4f} "
          f"ratio={h_star_fwd/h_star_rev:.3f}", flush=True)
    h_c = hitting(100, cycle(100), 0, 50)
    h_p = hitting(100, path(100), 0, 99)
    h_p_rev = hitting(100, path(100), 99, 0)
    print(f"C100 antipode H={h_c:.4f} commute={2*h_c:.4f} (2mR=5000)", flush=True)
    print(f"P100 end->end H={h_p:.4f} reverse H={h_p_rev:.4f}", flush=True)
    n, e, idx = grid(31)
    h_g = hitting(n, e, idx(0, 0), idx(30, 30))
    h_g_rev = hitting(n, e, idx(30, 30), idx(0, 0))
    print(f"grid31 corner H={h_g:.4f} reverse H={h_g_rev:.4f} implied R={h_g/1860:.6f}", flush=True)
    e_l, n_l = lollipop()
    h_l_fwd = hitting(n_l, e_l, 1, n_l - 1)   # clique node -> path end
    h_l_rev = hitting(n_l, e_l, n_l - 1, 1)
    print(f"lollipop K20+path20 clique->end H={h_l_fwd:.2f} end->clique H={h_l_rev:.2f} "
          f"ratio={h_l_fwd/h_l_rev:.3f}", flush=True)
    rng = np.random.default_rng(7)
    adj_star = [[i for i in range(1, 101)]] + [[0]] * 100
    s = mc_hitting(adj_star, 0, 1, 4000, rng)
    print(f"MC star center->leaf mean={s.mean():.2f} se={s.std(ddof=1)/np.sqrt(len(s)):.2f} "
          f"median={np.median(s):.1f} exact=199 reps=4000", flush=True)
    adj_c = [[(i - 1) % 100, (i + 1) % 100] for i in range(100)]
    s = mc_hitting(adj_c, 0, 50, 4000, rng)
    print(f"MC C100 antipode mean={s.mean():.2f} se={s.std(ddof=1)/np.sqrt(len(s)):.2f} "
          f"median={np.median(s):.1f} exact=2500 reps=4000", flush=True)


if __name__ == "__main__":
    main()
