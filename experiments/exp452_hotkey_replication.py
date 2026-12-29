"""exp452 follow-up (Uncertainty451): replication splits reads but not writes
for Zipf hot keys; caching top keys and salting remove/split the source.
Bounded-loads outcome depends on arrival order; weighted vnode rounding is
dominated by the min-1 floor, not the rounding rule, while deterministic
weighted partition leaves only multinomial noise. Alternatives: replication
fixes both read/write / cache helps only proportionally to hit rate /
rounding optimization fixes weighted imbalance. Load summaries use max/mean
(an extreme statistic) with rep sd."""
import bisect, math, os, random, statistics

SCALE = float(os.environ.get("SCALE", "1"))

def ring(N, V, rng):
    return sorted((rng.random(), n) for n in range(N) for _ in range(V))

def summ(label, vals):
    print(f"{label} n={len(vals)} mean={statistics.mean(vals):.4f} "
          f"med={statistics.median(vals):.4f} sd={statistics.pstdev(vals):.4f}",
          flush=True)

def zipf_weights(s, Kd=100000):
    w = [(i + 1) ** -s for i in range(Kd)]
    tot = sum(w)
    return [x / tot for x in w]

def replica_nodes(pts, xs, x, r):
    idx = bisect.bisect_left(xs, x) % len(pts)
    nodes, j = [], idx
    while len(nodes) < r:
        nd = pts[j % len(pts)][1]
        if nd not in nodes:
            nodes.append(nd)
        j += 1
    return nodes

def main():
    reps = 20 if SCALE >= 0.5 else 3
    N, V = 100, 100
    for s in (1.0, 1.2):
        w = zipf_weights(s)
        print(f"zipf s{s} top1={w[0]:.4f} top100={sum(w[:100]):.4f} "
              f"top1000={sum(w[:1000]):.4f}", flush=True)
        for r in (1, 3, 10):
            rng = random.Random(45200 + int(s * 10) * 100 + r)
            read_max, write_max = [], []
            for _ in range(reps):
                pts = ring(N, V, rng); xs = [p[0] for p in pts]
                rl, wl = [0.0] * N, [0.0] * N
                for wi in w:
                    nodes = replica_nodes(pts, xs, rng.random(), r)
                    for nd in nodes:
                        rl[nd] += wi / r
                        wl[nd] += wi
                read_max.append(max(rl) * N)
                write_max.append(max(wl) / (sum(wl) / N))
            summ(f"repl s{s} r{r} read_max/mean", read_max)
            summ(f"repl s{s} r{r} write_max/mean", write_max)
        # cache top K: backend load renormalized to remaining mass
        for K in (100, 1000):
            rng = random.Random(45300 + int(s * 10) * 100 + K)
            maxs = []
            rem = w[K:]; rem_tot = sum(rem)
            for _ in range(reps):
                pts = ring(N, V, rng); xs = [p[0] for p in pts]
                load = [0.0] * N
                for wi in rem:
                    nd = pts[bisect.bisect_left(xs, rng.random()) % len(pts)][1]
                    load[nd] += wi / rem_tot
                maxs.append(max(load) * N)
            summ(f"cache s{s} top{K} hit={sum(w[:K]):.4f} backend_max/mean", maxs)
        # salting top key into S subkeys (only s=1 headline, s=1.2 robustness)
        for S in (10, 100):
            rng = random.Random(45400 + int(s * 10) * 100 + S)
            maxs = []
            for _ in range(reps):
                pts = ring(N, V, rng); xs = [p[0] for p in pts]
                load = [0.0] * N
                for _ in range(S):
                    nd = pts[bisect.bisect_left(xs, rng.random()) % len(pts)][1]
                    load[nd] += w[0] / S
                for wi in w[1:]:
                    nd = pts[bisect.bisect_left(xs, rng.random()) % len(pts)][1]
                    load[nd] += wi
                maxs.append(max(load) * N)
            summ(f"salt s{s} S{S} max/mean", maxs)

    # bounded loads arrival order
    def bounded(order, seed, Nb=100, Vb=10, K=100000, c=1.25):
        rng = random.Random(seed)
        pts = ring(Nb, Vb, rng); xs = [p[0] for p in pts]
        keys = [rng.random() for _ in range(K)]
        if order == "sorted":
            keys.sort()
        elif order == "rev":
            keys.sort(reverse=True)
        cap = c * K / Nb; load = [0] * Nb; moved = 0; hops = 0
        for x in keys:
            idx = bisect.bisect_left(xs, x) % len(pts)
            seen, j, h = set(), idx, 0
            while True:
                nd = pts[j % len(pts)][1]
                if nd not in seen:
                    seen.add(nd)
                    if load[nd] < cap or len(seen) == Nb:
                        load[nd] += 1
                        moved += nd != pts[idx][1]
                        hops += h
                        break
                    h += 1
                j += 1
        return moved / K, hops / K
    breps = 10 if SCALE >= 0.5 else 2
    for order in ("random", "sorted", "rev"):
        vals = [bounded(order, 45500 + t) for t in range(breps)]
        summ(f"bounded {order} moved_frac", [v[0] for v in vals])
        summ(f"bounded {order} hops", [v[1] for v in vals])

    # weighted allocation
    wreps = 50 if SCALE >= 0.5 else 5
    for method in ("round_min1", "largest_remainder_min1", "deterministic"):
        rng = random.Random(45600)
        maxs = []
        for _ in range(wreps):
            w = [math.exp(rng.gauss(0, 1)) for _ in range(N)]
            tot = sum(w); share = [x / tot for x in w]
            if method == "deterministic":
                K = 20000; load = [0] * N; cum, a = [], 0.0
                for sh in share:
                    a += sh; cum.append(a)
                for _ in range(K):
                    load[bisect.bisect_left(cum, rng.random())] += 1
                maxs.append(max(load[i] / K / share[i] for i in range(N)))
            else:
                Vb = 10; total_v = N * Vb
                if method == "round_min1":
                    vs = [max(1, round(Vb * wi / statistics.mean(w))) for wi in w]
                else:
                    raw = [total_v * sh for sh in share]
                    vs = [max(1, int(x)) for x in raw]
                    while sum(vs) > total_v:
                        i = max(range(N), key=lambda i: vs[i])
                        if vs[i] <= 1:
                            break
                        vs[i] -= 1
                    while sum(vs) < total_v:
                        i = max(range(N), key=lambda i: raw[i] - vs[i])
                        vs[i] += 1
                pts = sorted((rng.random(), n) for n in range(N)
                             for _ in range(vs[n]))
                load = [0.0] * N
                for i, (x, node) in enumerate(pts):
                    prev = pts[i - 1][0] if i else pts[-1][0] - 1.0
                    load[node] += x - prev
                maxs.append(max(load[i] / share[i] for i in range(N)))
        summ(f"weighted {method} max_util", maxs)

if __name__ == "__main__":
    main()
