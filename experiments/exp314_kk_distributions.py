"""exp314 (Uncertainty313): does KK differencing residual depend on the
distribution tail? Same instances, KK vs greedy LPT vs random signing."""
import heapq, math, os, random, statistics

SCALE = float(os.environ.get("SCALE", "1"))

def kk(a):
    h = [-x for x in a]
    heapq.heapify(h)
    while len(h) > 1:
        x = -heapq.heappop(h); y = -heapq.heappop(h)
        heapq.heappush(h, -(x - y))
    return -h[0]

def greedy(a):
    diff = 0.0
    for x in sorted(a, reverse=True):
        diff = abs(diff - x) if diff >= x else x - diff
        # equivalent: assign x to lighter side
    return diff

def greedy2(a):
    s1 = s2 = 0.0
    for x in sorted(a, reverse=True):
        if s1 <= s2: s1 += x
        else: s2 += x
    return abs(s1 - s2)

DISTS = {
    "uniform01": lambda r: r.random(),
    "uniform02": lambda r: 2 * r.random(),
    "exponential1": lambda r: r.expovariate(1.0),
    "pareto_a3": lambda r: (2/3) * r.random() ** (-1/3),
    "lognormal_s1": lambda r: math.exp(r.gauss(0, 1)),
    "bimodal": lambda r: 0.1 if r.random() < 0.5 else 1.9,
    "int1000": lambda r: float(r.randint(1, 1000)),
}

def run(name, n, reps, rng):
    gen = DISTS[name]
    kk_res, gr_res = [], []
    for _ in range(reps):
        a = [gen(rng) for _ in range(n)]
        kk_res.append(kk(a)); gr_res.append(greedy2(a))
    def stats(v):
        med = statistics.median(v)
        return (f"median {med:.6g} mean {statistics.mean(v):.6g} "
                f"q90 {sorted(v)[int(0.9*len(v))-1]:.6g} log10med "
                f"{math.log10(med) if med > 0 else float('-inf'):.3f} zeros {sum(1 for x in v if x == 0)}")
    print(f"{name} n={n} reps={reps} KK {stats(kk_res)}")
    print(f"{name} n={n} reps={reps} greedy {stats(gr_res)}")
    return statistics.median(kk_res), statistics.median(gr_res)

def main():
    rng = random.Random(20261228)
    reps = max(6, int(60 * SCALE))
    med = {}
    for name in DISTS:
        med[name] = run(name, 100, reps, rng)
    print(f"ratio pareto_a3/uniform02 KK median: {med['pareto_a3'][0]/med['uniform02'][0]:.6g}")
    print(f"ratio greedy/KK uniform01 median: {med['uniform01'][1]/med['uniform01'][0]:.6g}")
    # robustness n=200
    for name in ("uniform01", "exponential1"):
        m200 = run(name, 200, reps, rng)
        print(f"ratio n200/n100 {name} KK median: {m200[0]/med[name][0]:.6g}")
    # diagnostic: KK residual quantiles (mean/median separation under heavy tails)
    rngq = random.Random(999)
    for name in ("uniform01", "exponential1", "pareto_a3", "lognormal_s1"):
        gen = DISTS[name]; vals = []
        for _ in range(max(20, int(400 * SCALE))):
            vals.append(kk([gen(rngq) for _ in range(100)]))
        vals.sort(); m = len(vals)
        qs = " ".join(f"q{int(q*100)}={vals[min(m-1,int(q*m))]:.6g}" for q in (0.5, 0.75, 0.9, 0.95, 0.99))
        print(f"KK quantiles {name}: {qs} max={vals[-1]:.6g} mean={statistics.mean(vals):.6g} frac>0.01={sum(1 for v in vals if v>0.01)/m:.3f}")
    # second seed headline check
    rng2 = random.Random(4242)
    for name in ("uniform01", "exponential1", "pareto_a3"):
        run(name, 100, reps, rng2)

if __name__ == "__main__":
    main()
