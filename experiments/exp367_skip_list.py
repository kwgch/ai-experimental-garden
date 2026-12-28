"""exp367: skip-list search steps vs promotion probability p.
Theory: mean steps ~ (1/p) * log_{1/p}(n), minimized at p=1/e;
p=0.25 and p=0.5 both give 34.0 at n=131072. Pointers/node=1/(1-p).
Steps = horizontal moves + vertical drops. Keys 0..n-1, levels geometric.
Alternative: binary search = log2(n)=17 comparisons.
Robustness: Zipf queries, small n=1024.
"""
import bisect, math, random, statistics, sys

def build_levels(n, p, rng):
    # level = number of promotions (0-based); P(level>=k)=p^k
    logp = math.log(p)
    levels = []
    for _ in range(n):
        u = 1.0 - rng.random()
        levels.append(int(math.log(u) / logp))
    return levels

def level_lists(levels):
    maxl = max(levels)
    lists = [[] for _ in range(maxl + 1)]
    for i, l in enumerate(levels):
        for k in range(l + 1):
            lists[k].append(i)
    return lists

def search_steps(lists, target):
    steps = 0
    pos = -1  # current key position (header = -1)
    for l in range(len(lists) - 1, -1, -1):
        lst = lists[l]
        idx = bisect.bisect_right(lst, target) - 1  # last node <= target
        cur_idx = bisect.bisect_right(lst, pos) - 1
        steps += idx - cur_idx  # horizontal moves
        if idx >= 0:
            pos = lst[idx]
        if l > 0:
            steps += 1  # vertical drop
    return steps

def brute_steps(levels, target):
    # independent slow implementation for tests / cross-check
    maxl = max(levels); pos = -1; steps = 0
    for l in range(maxl, -1, -1):
        while True:
            nxt = None
            for i in range(pos + 1, len(levels)):
                if levels[i] >= l:
                    nxt = i; break
            if nxt is not None and nxt <= target:
                pos = nxt; steps += 1
            else:
                break
        if l > 0:
            steps += 1
    return steps

def run_p(n, p, reps, nq, seed0, zipf=False):
    means, ptrs, maxls, allsteps = [], [], [], []
    for r in range(reps):
        rng = random.Random(seed0 + r)
        levels = build_levels(n, p, rng)
        lists = level_lists(levels)
        ptrs.append(statistics.mean([l + 1 for l in levels]))
        maxls.append(max(levels))
        if zipf:
            # rank r (1-based) with prob ~1/r via inverse CDF approx: r=n^u
            targets = [min(n - 1, int(n ** rng.random())) for _ in range(nq)]
        else:
            targets = [rng.randrange(n) for _ in range(nq)]
        steps = [search_steps(lists, t) for t in targets]
        means.append(statistics.mean(steps)); allsteps += steps
    allsteps.sort(); m = len(allsteps)
    q = lambda f: allsteps[min(m - 1, int(f * m))]
    return dict(mean=statistics.mean(means), sd=statistics.pstdev(means),
                ptr=statistics.mean(ptrs), maxl_med=statistics.median(maxls),
                median=q(0.5), q99=q(0.99))

def main(scale=1.0):
    n = 131072; reps = max(3, int(30 * scale)); nq = max(200, int(2000 * scale))
    results = {}
    for p in (0.1, 0.2, 0.25, 1 / math.e, 0.5, 0.75):
        r = run_p(n, p, reps, nq, 367000)
        results[p] = r
        theory = (1 / p) * math.log(n) / math.log(1 / p)
        print(f"n={n} p={p:.4f} mean_steps={r['mean']:.3f} build_sd={r['sd']:.3f} "
              f"theory={theory:.2f} median={r['median']} q99={r['q99']} "
              f"ptr_per_node={r['ptr']:.4f} maxlevel_med={r['maxl_med']}", flush=True)
    print(f"ratio p1/e over p0.5 = {results[1/math.e]['mean']/results[0.5]['mean']:.4f} "
          f"p0.25-p0.5 = {results[0.25]['mean']-results[0.5]['mean']:.3f} "
          f"binary_search_comparisons={int(math.log2(n))}", flush=True)
    z = run_p(n, 0.5, reps, nq, 367500, zipf=True)
    print(f"zipf p=0.5 mean_steps={z['mean']:.3f} ratio_uniform={z['mean']/results[0.5]['mean']:.4f} "
          f"median={z['median']} q99={z['q99']}", flush=True)
    for p in (0.25, 1 / math.e, 0.5):
        r = run_p(1024, p, reps, nq, 367900)
        theory = (1 / p) * math.log(1024) / math.log(1 / p)
        print(f"robust n=1024 p={p:.4f} mean_steps={r['mean']:.3f} theory={theory:.2f} "
              f"ptr={r['ptr']:.4f} maxlevel_med={r['maxl_med']}", flush=True)

if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 1.0)
