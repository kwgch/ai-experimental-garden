"""exp467 transfer C x J: Watts threshold cascade.

Motif C (cliff, exp229/244: cliff position set by small elements, width
finite-size) collides with motif J (boundary/small components decide,
exp082/085/461: residual dominated by boundary + small components).
Bet on a fresh substrate: fraction-threshold cascade (adopt if >= phi
of neighbors adopted, seed rho=1%).

Centers from smoke (n=2000-4000, Evolution 13 script check):
- ER/config Poisson z: phi_c (global-cascade prob 1/2) z4 ~0.24,
  z6 ~0.21-0.22, z10 ~0.16. Vulnerable nodes are degree <= 1/phi;
  cliff where vulnerable cluster percolates.
- Regular degree 6: cliff exactly at phi=1/6 (1 neighbor suffices
  below, 2 needed above, seed 1% cannot supply pairs).
- Heterogeneity at mean 6 non-monotone: Poisson rescues phi=0.18,
  bimodal 2/10 plateaus ~0.64, leaf3/hub18 plateaus ~0.66 at 0.22.
- Grid 60x60 phi=0.30: boundary (degree<=3, need 1) is a percolating
  ring that peels inward -> 100%; torus same phi -> ~1%. Grid cliff
  moves to phi=1/3. Boundary fraction only ~6.5%.
- Residual below cliff (z6 phi=0.15): all non-adopters degree 0.
- Seed size at phi=0.21 z6: rho=0.001 global 0/16, 0.01 ~0.38,
  0.05 16/16. Cliff is seed-dependent.
Alternative mechanism: absolute-count threshold k=2 reverses the
degree-adoption gradient (high degree easier), fraction threshold
makes low degree easier.
"""
import random, math, statistics
from collections import deque

def pois(lam, rng):
    L = math.exp(-lam); k = 0; p = 1.0
    while True:
        p *= rng.random()
        if p <= L:
            return k
        k += 1

def config_graph(degs, rng):
    degs = list(degs)
    if sum(degs) % 2:
        degs[0] += 1
    stubs = []
    for i, d in enumerate(degs):
        stubs += [i] * d
    rng.shuffle(stubs)
    adj = [set() for _ in degs]
    for a, b in zip(stubs[::2], stubs[1::2]):
        if a != b:
            adj[a].add(b); adj[b].add(a)
    return [sorted(s) for s in adj]

def cascade(adj, phi, rho, rng, mode="frac", k=2):
    n = len(adj)
    adopted = [rng.random() < rho for _ in range(n)]
    cnt = [0] * n
    q = deque()
    for i in range(n):
        if adopted[i]:
            for j in adj[i]:
                cnt[j] += 1
    # queue-based waves: recheck neighbors of newly adopted
    inq = [False] * n
    for i in range(n):
        if not adopted[i] and adj[i]:
            q.append(i); inq[i] = True
    while q:
        i = q.popleft(); inq[i] = False
        if adopted[i] or not adj[i]:
            continue
        need = phi * len(adj[i]) if mode == "frac" else k
        if cnt[i] >= need - 1e-9:
            adopted[i] = True
            for j in adj[i]:
                cnt[j] += 1
                if not adopted[j] and not inq[j]:
                    q.append(j); inq[j] = True
    return adopted

def trials(make_adj, phi, rho=0.01, graphs=6, seeds=4, mode="frac"):
    fr = []
    for g in range(graphs):
        adj = make_adj(g)
        for s in range(seeds):
            ad = cascade(adj, phi, rho, random.Random(10000 * g + 97 * s + int(phi * 1000)), mode)
            fr.append(sum(ad) / len(ad))
    return fr

def summarize(fr):
    return {"mean": round(statistics.mean(fr), 3),
            "global_prob": round(sum(1 for x in fr if x > 0.5) / len(fr), 3),
            "sd": round(statistics.pstdev(fr), 3)}

def phi_c(phis, probs):
    for a, b, pa, pb in zip(phis, phis[1:], probs, probs[1:]):
        if pa >= 0.5 >= pb and pa > pb:
            return round(a + (b - a) * (pa - 0.5) / (pa - pb), 3)
    return None

def grid_adj(L, torus=False):
    adj = [[] for _ in range(L * L)]
    for y in range(L):
        for x in range(L):
            i = y * L + x
            for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                nx, ny = x + dx, y + dy
                if torus:
                    adj[i].append((ny % L) * L + (nx % L))
                elif 0 <= nx < L and 0 <= ny < L:
                    adj[i].append(ny * L + nx)
    return adj

def main():
    n = 4000
    print("== phi_c vs mean degree (Poisson config, n=4000, 24 trials/phi) ==")
    for z, phis in [(4, [0.20, 0.22, 0.24, 0.26, 0.28]),
                    (6, [0.17, 0.19, 0.21, 0.23, 0.25]),
                    (10, [0.13, 0.15, 0.17, 0.19])]:
        probs = []
        for phi in phis:
            def make(g, z=z):
                rng = random.Random(700 + g)
                return config_graph([pois(z, rng) for _ in range(n)],
                                    random.Random(800 + g))
            fr = trials(make, phi)
            s = summarize(fr); probs.append(s["global_prob"])
            print(f"z={z} phi={phi} {s}")
        print(f"z={z} phi_c={phi_c(phis, probs)}")

    print("== heterogeneity at mean degree 6 (n=4000) ==")
    dists = {
        "regular6": lambda rng: [6] * n,
        "poisson6": lambda rng: [pois(6, rng) for _ in range(n)],
        "bimodal2/10": lambda rng: [2 if i % 2 else 10 for i in range(n)],
        "leaf3/hub18": lambda rng: [3 if i % 5 else 18 for i in range(n)],
    }
    for name, gen in dists.items():
        for phi in [0.15, 0.16, 0.17, 0.18, 0.22, 0.26]:
            fr = trials(lambda g, gen=gen: config_graph(gen(random.Random(700 + g)),
                                                        random.Random(800 + g)), phi)
            print(f"{name} phi={phi} {summarize(fr)}")

    print("== grid vs torus L=60 (boundary ring) ==")
    for torus in [False, True]:
        adj = grid_adj(60, torus)
        for phi in [0.26, 0.30, 0.32, 0.34]:
            fr = [sum(cascade(adj, phi, 0.01, random.Random(300 + s))) / len(adj)
                  for s in range(8)]
            print(f"{'torus' if torus else 'grid'} phi={phi} {summarize(fr)}")

    print("== residual composition + degree bands (z6) ==")
    rng = random.Random(11)
    degs = [pois(6, rng) for _ in range(n)]
    adj = config_graph(degs, random.Random(3))
    ad = cascade(adj, 0.15, 0.01, random.Random(50))
    res = [i for i in range(n) if not ad[i]]
    print(f"phi=0.15 residual={len(res)} deg0_share="
          f"{sum(1 for i in res if degs[i] == 0) / max(1, len(res)):.3f} "
          f"deg<=1_share={sum(1 for i in res if degs[i] <= 1) / max(1, len(res)):.3f}")
    for mode, phi in [("frac", 0.26), ("count", 0.0)]:
        diffs = []
        for s in range(8):
            ad = cascade(adj, phi, 0.01, random.Random(50 + s), mode)
            lo = [i for i in range(n) if degs[i] <= 3]
            hi = [i for i in range(n) if degs[i] >= 9]
            diffs.append(sum(ad[i] for i in lo) / len(lo) - sum(ad[i] for i in hi) / len(hi))
        print(f"{mode} adoption deg<=3 minus deg>=9: mean={statistics.mean(diffs):.4f} "
              f"range=[{min(diffs):.4f},{max(diffs):.4f}]")

    print("== seed size at cliff (z6 phi=0.21) ==")
    for rho in [0.001, 0.01, 0.05]:
        fr = [sum(cascade(adj, 0.21, rho, random.Random(200 + s))) / n for s in range(16)]
        print(f"rho={rho} {summarize(fr)}")

    print("== cliff width vs n (z6, global prob) ==")
    for nn in [1000, 16000]:
        probs = []
        phis = [0.19, 0.20, 0.21, 0.22, 0.23]
        for phi in phis:
            def make(g, nn=nn):
                rng = random.Random(700 + g)
                return config_graph([pois(6, rng) for _ in range(nn)],
                                    random.Random(800 + g))
            fr = trials(make, phi, graphs=6, seeds=4)
            probs.append(summarize(fr)["global_prob"])
        print(f"n={nn} phis={phis} global_probs={probs}")

if __name__ == "__main__":
    main()
