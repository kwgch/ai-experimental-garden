"""exp470 follow-up (Uncertainty467): boundary-ring ignition L-dependence.

exp467: grid phi=0.30 (interior deg4 needs 2, edge deg3/corner deg2 need 1)
global cascade 7/8 at L=60, torus 0.011; the one failure was consistent
with no seed on the boundary ring. Quantitative claim to test: ignition
iff >=1 seed on the ring (ring spreads 1-D, layer-2 corners see 2 ring
neighbors, peel inward), so P(global) = 1-(1-rho)^(4L-4) + small interior
pair term. Controls: interior-only seeds (same count, no ring) should
almost never ignite; one boundary seed always; one interior seed never.
phi cliff: 0.25 interior needs 1 (any seed ignites, torus too), 0.34 edge
needs 2 (ring not vulnerable, frozen at any L). Robustness: 10% of ring
nodes deleted (holes). Plateau decomposition: bimodal 2/10 phi=0.18 and
leaf3/hub18 phi=0.22 adoption by degree class (exp467 plateaus
0.878/0.773).
"""
import random, math, statistics, sys
sys.path.insert(0, "/home/hatch/workspace/experimental-garden/experiments")
from exp467_transfer_cj_cascade import grid_adj, config_graph, pois
from collections import deque

def cascade_seeds(adj, phi, seed_set):
    n = len(adj)
    adopted = [i in seed_set for i in range(n)]
    cnt = [0] * n
    for i in seed_set:
        for j in adj[i]:
            cnt[j] += 1
    q = deque(i for i in range(n) if not adopted[i] and adj[i])
    inq = [not adopted[i] and bool(adj[i]) for i in range(n)]
    while q:
        i = q.popleft(); inq[i] = False
        if adopted[i] or not adj[i]:
            continue
        if cnt[i] >= phi * len(adj[i]) - 1e-9:
            adopted[i] = True
            for j in adj[i]:
                cnt[j] += 1
                if not adopted[j] and not inq[j]:
                    q.append(j); inq[j] = True
    return adopted

def ring_nodes(L):
    return [y * L + x for y in range(L) for x in range(L)
            if x in (0, L - 1) or y in (0, L - 1)]

def trial_global(L, phi, rho, rng, mode="all", hole_p=0.0):
    adj = grid_adj(L, torus=(mode == "torus"))
    ring = set(ring_nodes(L))
    if hole_p:  # delete ring nodes: isolate them (degree 0, never adopt)
        holes = {i for i in ring if rng.random() < hole_p}
        adj = [[j for j in nbrs if j not in holes] if i not in holes else []
               for i, nbrs in enumerate(adj)]
        ring -= holes
    seeds = set()
    for i in range(L * L):
        if mode == "interior" and i in ring:
            continue
        if rng.random() < rho:
            seeds.add(i)
    ad = cascade_seeds(adj, phi, seeds)
    return sum(ad) / len(ad)

def gp(fracs):
    return sum(1 for f in fracs if f > 0.5) / len(fracs)

def main():
    smoke = "--smoke" in sys.argv
    T = 60 if smoke else 400
    print("== 1. L sweep phi=0.30 rho=0.01: P(global) vs 1-0.99^(4L-4) ==")
    for L in [15, 30, 60, 120]:
        rng = random.Random(10 + L)
        fr = [trial_global(L, 0.30, 0.01, rng) for _ in range(T)]
        print(f"L={L}: global={gp(fr):.3f} mean_frac={statistics.mean(fr):.3f} "
              f"formula={1 - 0.99 ** (4 * L - 4):.3f} trials={T}")
    print("== 2. rho sweep L=60 phi=0.30 ==")
    for rho in [0.001, 0.003, 0.01, 0.03]:
        rng = random.Random(20)
        fr = [trial_global(60, 0.30, rho, rng) for _ in range(T)]
        print(f"rho={rho}: global={gp(fr):.3f} formula={1 - (1 - rho) ** 236:.3f}")
    print("== 3. controls L=60 phi=0.30 ==")
    rng = random.Random(30)
    fr = [trial_global(60, 0.30, 0.01, rng, mode="interior") for _ in range(T)]
    print(f"interior-only seeds rho=0.01: global={gp(fr):.3f} mean_frac={statistics.mean(fr):.4f}")
    adj = grid_adj(60); ring = ring_nodes(60)
    one_b = [sum(cascade_seeds(adj, 0.30, {ring[k * 29 % len(ring)]})) / 3600
             for k in range(8)]
    one_i = [sum(cascade_seeds(adj, 0.30, {30 * 60 + 30 + k})) / 3600
             for k in range(8)]
    print(f"single boundary seed fracs={[round(f,3) for f in one_b]}")
    print(f"single interior seed fracs={[round(f,4) for f in one_i]}")
    print("== 4. phi cliff L=60 (and L=120 at 0.34) ==")
    for phi, L, mode in [(0.25, 60, "all"), (0.25, 60, "torus"),
                         (0.34, 60, "all"), (0.34, 120, "all")]:
        rng = random.Random(40)
        fr = [trial_global(L, phi, 0.01, rng, mode=mode) for _ in range(T // 2)]
        print(f"phi={phi} L={L} {mode}: global={gp(fr):.3f} mean_frac={statistics.mean(fr):.3f}")
    print("== 5. robustness: 10% ring holes, L=60 phi=0.30 rho=0.01 ==")
    rng = random.Random(50)
    fr = [trial_global(60, 0.30, 0.01, rng, hole_p=0.10) for _ in range(T)]
    print(f"holes10%: global={gp(fr):.3f} mean_frac={statistics.mean(fr):.3f} (no-hole formula 0.907)")
    print("== 6. plateau decomposition by degree class (n=4000) ==")
    n = 4000
    for name, gen, phi in [("bimodal2/10", lambda rng: [2 if i % 2 else 10 for i in range(n)], 0.18),
                           ("leaf3/hub18", lambda rng: [3 if i % 5 else 18 for i in range(n)], 0.22)]:
        tot, by_deg = [], {}
        for g in range(6 if smoke else 24):
            rng = random.Random(700 + g)
            degs = gen(rng)
            adj = config_graph(degs, random.Random(800 + g))
            seeds = {i for i in range(n) if rng.random() < 0.01}
            ad = cascade_seeds(adj, phi, seeds)
            tot.append(sum(ad) / n)
            for i in range(n):
                a, b = by_deg.get(degs[i], (0, 0))
                by_deg[degs[i]] = (a + ad[i], b + 1)
        full = sum(1 for f in tot if f > 0.99) / len(tot)
        frozen = sum(1 for f in tot if f < 0.15) / len(tot)
        print(f"{name} phi={phi}: adoption={statistics.mean(tot):.3f} "
              f"full_trials={full:.3f} frozen_trials={frozen:.3f} " +
              " ".join(f"deg{d}={a/b:.3f}" for d, (a, b) in sorted(by_deg.items())))

if __name__ == "__main__":
    main()
