"""exp449: consistent hashing. Imbalance is set by vnodes-per-node V and
max-selection over N, not by total points NV. Key movement on node addition
equals the new node's arc share; modulo hashing moves ~N/(N+1). Zipf key
popularity is dominated by single hot keys that vnodes cannot split.
Bounded loads move roughly the arc excess mass. Alternative mechanisms:
total points NV determines imbalance / vnodes fix every imbalance.
Load summaries separate mean/median/max and CV (max is an extreme statistic).
"""
import bisect, math, os, random, statistics

SCALE = float(os.environ.get("SCALE", "1"))

def ring(N, V, rng, weights=None):
    pts = []
    for node in range(N):
        v = V if weights is None else max(
            1, round(V * weights[node] / statistics.mean(weights)))
        for _ in range(v):
            pts.append((rng.random(), node))
    pts.sort()
    return pts

def arc_loads(pts, N):
    load = [0.0] * N
    for i, (x, node) in enumerate(pts):
        prev = pts[i - 1][0] if i else pts[-1][0] - 1.0
        load[node] += x - prev
    return load

def owner(pts, xs, x):
    return pts[bisect.bisect_left(xs, x) % len(pts)][1]

def summ(label, vals):
    print(f"{label} n={len(vals)} mean={statistics.mean(vals):.4f} "
          f"med={statistics.median(vals):.4f} sd={statistics.pstdev(vals):.4f}",
          flush=True)

def main():
    R = 200 if SCALE >= 0.5 else 20
    for N, V in [(300, 30), (30, 300), (100, 100), (1000, 10)]:
        rng = random.Random(44900 + N * 7 + V)
        maxs, cvs, meds = [], [], []
        for _ in range(R):
            load = arc_loads(ring(N, V, rng), N)
            maxs.append(max(load) * N)
            meds.append(statistics.median(load) * N)
            cvs.append(statistics.pstdev(load) / statistics.mean(load))
        summ(f"arc N{N} V{V} max/mean", maxs)
        summ(f"arc N{N} V{V} med/mean", meds)
        summ(f"arc N{N} V{V} cv", cvs)
        print(f"arc N{N} V{V} cv_theory={math.sqrt((N-1)/(N*V+1)):.4f} "
              f"max_gauss_approx={1 + math.sqrt(2*math.log(N)/V):.4f}",
              flush=True)

    # movement: add one node, N=30 V=10; exact share of new node = movement
    rng = random.Random(44950)
    moves = []
    for _ in range(R * 2):
        pts = ring(30, 10, rng)
        new = sorted(pts + [(rng.random(), 30) for _ in range(10)])
        load = arc_loads(new, 31)
        moves.append(load[30])
    summ("move_consistent N30 V10 share", moves)
    print(f"move_consistent theory mean={1/31:.4f}", flush=True)
    rng = random.Random(44951)
    K = 200000 if SCALE >= 0.5 else 20000
    keys = [rng.randrange(10**9) for _ in range(K)]
    print(f"move_modulo N30 K{K} "
          f"frac={sum(1 for x in keys if x % 30 != x % 31) / K:.4f} "
          f"theory={30/31:.4f}", flush=True)
    print(f"move_modulo N100 frac="
          f"{sum(1 for x in keys if x % 100 != x % 101) / K:.4f}", flush=True)

    # Zipf popularity: distinct keys with weights, each key hashed once
    for s, N, V in [(1.0, 1000, 100), (1.0, 100, 100), (0.8, 1000, 100)]:
        Kd = 100000
        w = [(i + 1) ** -s for i in range(Kd)]
        tot = sum(w); w = [x / tot for x in w]
        rng = random.Random(44960 + int(s * 10) + N)
        reps = 20 if SCALE >= 0.5 else 3
        maxs = []
        for _ in range(reps):
            pts = ring(N, V, rng); xs = [p[0] for p in pts]
            load = [0.0] * N
            for wi in w:
                load[owner(pts, xs, rng.random())] += wi
            maxs.append(max(load) * N)
        summ(f"zipf s{s} N{N} V{V} max/mean", maxs)
        print(f"zipf s{s} top1_share={w[0]:.4f} top1_x_N{N}={w[0]*N:.2f} "
              f"effK={1/sum(x*x for x in w):.1f}", flush=True)

    # bounded loads, sequential keys
    for V, c in [(10, 1.25), (10, 1.1), (100, 1.25), (1, 1.25)]:
        rng = random.Random(44970 + V)
        N = 100; K = 100000 if SCALE >= 0.5 else 10000
        reps = 10 if SCALE >= 0.5 else 2
        fracs, hops, maxs = [], [], []
        for _ in range(reps):
            pts = ring(N, V, rng); xs = [p[0] for p in pts]
            load = [0] * N; cap = c * K / N; moved = 0; hop_tot = 0
            for _ in range(K):
                idx = bisect.bisect_left(xs, rng.random()) % len(xs)
                primary = pts[idx][1]; node = primary; seen = {node}; h = 0
                while load[node] >= cap and len(seen) < N:
                    idx = (idx + 1) % len(xs)
                    if pts[idx][1] in seen:
                        continue
                    node = pts[idx][1]; seen.add(node); h += 1
                load[node] += 1; moved += node != primary; hop_tot += h
            fracs.append(moved / K); hops.append(hop_tot / K)
            maxs.append(max(load) / (K / N))
        summ(f"bounded V{V} c{c} moved_frac", fracs)
        summ(f"bounded V{V} c{c} hops_mean", hops)
        summ(f"bounded V{V} c{c} max/mean", maxs)

    # weighted capacities, vnodes proportional vs equal (robustness)
    for sigma, V in [(1.0, 100), (1.0, 10)]:
        for mode in ["equal", "prop"]:
            rng = random.Random(44980 + V)
            N = 100; maxu, cvu = [], []
            for _ in range(R // 2):
                cap = [math.exp(rng.gauss(0, sigma)) for _ in range(N)]
                pts = ring(N, V, rng, weights=cap if mode == "prop" else None)
                load = arc_loads(pts, N)
                util = [load[i] / cap[i] * sum(cap) for i in range(N)]
                maxu.append(max(util))
                cvu.append(statistics.pstdev(util) / statistics.mean(util))
            summ(f"weighted sigma{sigma} V{V} {mode} max_util", maxu)
            summ(f"weighted sigma{sigma} V{V} {mode} cv_util", cvu)

    # node failure: remove rem of 100, V=100
    for rem in [1, 25, 50]:
        rng = random.Random(44990 + rem)
        N = 100; ratios, maxs = [], []
        for _ in range(R // 2):
            pts = ring(N, 100, rng)
            before = arc_loads(pts, N)
            alive = [p for p in pts if p[1] >= rem]
            after = [0.0] * N
            for i, (x, node) in enumerate(alive):
                prev = alive[i - 1][0] if i else alive[-1][0] - 1.0
                after[node] += x - prev
            ratios.append(max(after) / max(before))
            maxs.append(max(after) * (N - rem))
        summ(f"fail rem{rem} max_ratio_after/before", ratios)
        summ(f"fail rem{rem} max/mean_after", maxs)

    # finite keys on top of arc imbalance
    for K in [3000, 30000]:
        rng = random.Random(44995 + K)
        N = 100; maxs, cvs = [], []
        reps = 50 if SCALE >= 0.5 else 5
        for _ in range(reps):
            pts = ring(N, 100, rng); xs = [p[0] for p in pts]
            load = [0] * N
            for _ in range(K):
                load[owner(pts, xs, rng.random())] += 1
            maxs.append(max(load) / (K / N))
            cvs.append(statistics.pstdev(load) / statistics.mean(load))
        summ(f"finite K{K} N100 V100 max/mean", maxs)
        summ(f"finite K{K} N100 V100 cv", cvs)
        print(f"finite K{K} cv_theory={math.sqrt(0.01 + 100/K):.4f}",
              flush=True)

if __name__ == "__main__":
    main()
