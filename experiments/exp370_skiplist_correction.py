"""exp370: skip-list finite-n correction form and cost-weighted optimum p.
Follow-up of Uncertainty369 / exp367. Decompose steps into horizontal H and
vertical drops V (= max level). Fit steps = A*ln(n) + B per p over
n=1024..262144; theory A=(1/p)/ln(1/p), p0.25 and p0.5 tie at 2.885.
Weighted cost w*H + V at n=131072 over p grid: theory optimum p moves
0.201 (w=0.25) -> 0.368 (w=1) -> 0.56 (w=4). Zipf queries: V fixed,
H shrinks. Alternative mechanism: binary search 17 comparisons (exp367).
"""
import bisect, math, random, statistics, sys

def build_levels(n, p, rng):
    logp = math.log(p)
    return [int(math.log(1.0 - rng.random()) / logp) for _ in range(n)]

def level_lists(levels):
    lists = [[] for _ in range(max(levels) + 1)]
    for i, l in enumerate(levels):
        for k in range(l + 1):
            lists[k].append(i)
    return lists

def search_hv(lists, target):
    H = V = 0; pos = -1
    for l in range(len(lists) - 1, -1, -1):
        lst = lists[l]
        idx = bisect.bisect_right(lst, target) - 1
        cur = bisect.bisect_right(lst, pos) - 1
        H += idx - cur
        if idx >= 0:
            pos = lst[idx]
        if l > 0:
            V += 1
    return H, V

def brute_hv(levels, target):
    H = V = 0; pos = -1
    for l in range(max(levels), -1, -1):
        while True:
            nxt = next((i for i in range(pos + 1, len(levels))
                        if levels[i] >= l), None)
            if nxt is not None and nxt <= target:
                pos = nxt; H += 1
            else:
                break
        if l > 0:
            V += 1
    return H, V

def run(n, p, reps, nq, seed0, zipf=False):
    Hs, Vs, means = [], [], []
    for r in range(reps):
        rng = random.Random(seed0 + r)
        lists = level_lists(build_levels(n, p, rng))
        if zipf:
            targets = [min(n - 1, int(n ** rng.random())) for _ in range(nq)]
        else:
            targets = [rng.randrange(n) for _ in range(nq)]
        hv = [search_hv(lists, t) for t in targets]
        Hs.append(statistics.mean([h for h, v in hv]))
        Vs.append(statistics.mean([v for h, v in hv]))
        means.append(Hs[-1] + Vs[-1])
    return dict(H=statistics.mean(Hs), V=statistics.mean(Vs),
                mean=statistics.mean(means), sd=statistics.pstdev(means))

def linfit(xs, ys):
    mx, my = statistics.mean(xs), statistics.mean(ys)
    A = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return A, my - A * mx

def main(scale=1.0):
    reps = max(3, int(12 * scale)); nq = max(200, int(1000 * scale))
    ns = [1024, 8192, 65536, 262144]
    if scale < 1:
        ns = [1024, 8192]
    print(f"reps={reps} nq={nq} ns={ns}", flush=True)
    for p in (0.1, 0.25, 1 / math.e, 0.5, 0.75):
        ys = []
        for n in ns:
            r = run(n, p, reps, nq, 370000 + n)
            ys.append(r['mean'])
            print(f"p={p:.4f} n={n} steps={r['mean']:.3f} sd={r['sd']:.3f} "
                  f"H={r['H']:.3f} V={r['V']:.3f} "
                  f"theory={(1/p)*math.log(n)/math.log(1/p):.2f}", flush=True)
        if len(ns) >= 3:
            A, B = linfit([math.log(n) for n in ns], ys)
            A2, B2 = linfit([math.log(n) for n in ns[1:]], ys[1:])
            print(f"fit p={p:.4f} A={A:.3f} B={B:.3f} theoryA={(1/p)/math.log(1/p):.3f} "
                  f"fit_excl_smallest A={A2:.3f} B={B2:.3f}", flush=True)
    # weighted cost optimum, fine p grid at n=131072
    n = 131072 if scale >= 1 else 8192
    grid = {}
    for pi in range(10, 85, 5):
        p = pi / 100
        r = run(n, p, reps, nq, 370900)
        grid[p] = r
        print(f"grid p={p:.2f} H={r['H']:.3f} V={r['V']:.3f} steps={r['mean']:.3f} "
              f"sd={r['sd']:.3f}", flush=True)
    for w in (0.25, 1.0, 4.0):
        best = min(grid.items(), key=lambda kv: w * kv[1]['H'] + kv[1]['V'])
        print(f"cost w={w}: best_p={best[0]:.2f} cost={w*best[1]['H']+best[1]['V']:.3f}",
              flush=True)
    # Zipf decomposition at p=0.5
    uni = run(n, 0.5, reps, nq, 371500)
    zipf = run(n, 0.5, reps, nq, 371500, zipf=True)
    print(f"zipf p=0.5 n={n}: H={zipf['H']:.3f} V={zipf['V']:.3f} steps={zipf['mean']:.3f} "
          f"uniform H={uni['H']:.3f} V={uni['V']:.3f} steps={uni['mean']:.3f} "
          f"H_ratio={zipf['H']/uni['H']:.4f} V_diff={zipf['V']-uni['V']:.3f}", flush=True)

if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 1.0)
