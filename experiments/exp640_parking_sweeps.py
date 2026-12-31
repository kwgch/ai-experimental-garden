"""exp640 follow-up: parking success n-sweep, m/n sweep, displacement scaling, Pollak circle."""
import math, random, statistics

def success_and_total(prefs, n):
    """Sorted criterion; total displacement identity sum(spots)-sum(prefs) on success (m=n)."""
    sp = sorted(prefs)
    ok = all(a <= i for i, a in enumerate(sp))
    total = n*(n+1)//2 - sum(p + 1 for p in prefs) if ok else None
    return ok, total

def formula(n, m):
    return math.exp(math.log(n-m+1) + (m-1)*math.log(n+1) - m*math.log(n))

def sweep_n(ns=(10, 20, 50, 100, 200, 500), reps=20000, seed=640):
    rng = random.Random(seed); rows = []
    for n in ns:
        succ = 0
        for _ in range(reps):
            prefs = rng.choices(range(n), k=n)
            succ += success_and_total(prefs, n)[0]
        rows.append((n, succ/reps, formula(n, n), (succ/reps)/(math.e/(n+1))))
        print("n_sweep", rows[-1], flush=True)
    return rows

def sweep_m(n=200, ratios=(0.5, 0.8, 0.9, 0.95, 1.0), reps=20000, seed=641):
    rng = random.Random(seed); rows = []
    for r in ratios:
        m = int(n*r); succ = 0
        for _ in range(reps):
            prefs = rng.choices(range(n), k=m)
            # general criterion: sorted a_i <= n-m+i
            succ += all(a <= n-m+i for i, a in enumerate(sorted(prefs)))
        rows.append((r, m, succ/reps, formula(n, m)))
        print("m_sweep", rows[-1], flush=True)
    return rows

def displacement_scaling(ns=(25, 50, 100, 200, 400), seed=642):
    rng = random.Random(seed); rows = []
    for n in ns:
        reps = max(20000, int(400/formula(n, n)))  # ~400 successes
        totals = []
        for _ in range(reps):
            prefs = rng.choices(range(n), k=n)
            ok, total = success_and_total(prefs, n)
            if ok:
                totals.append(total)
        mean = statistics.mean(totals)
        rows.append((n, reps, len(totals), mean, mean/n**1.5, statistics.median(totals)/n**1.5))
        print("disp", rows[-1], flush=True)
    xs = [math.log(r[0]) for r in rows]; ys = [math.log(r[3]) for r in rows]
    mx, my = statistics.mean(xs), statistics.mean(ys)
    slope = sum((x-mx)*(y-my) for x, y in zip(xs, ys))/sum((x-mx)**2 for x in xs)
    print("disp_slope", slope, flush=True)
    return rows, slope

def pollak_circle(n=101, m=100, reps=20000, seed=643):
    rng = random.Random(seed); bins = [0]*11
    for _ in range(reps):
        occ = [False]*n
        for _ in range(m):
            s = rng.randrange(n)
            while occ[s]:
                s = (s+1) % n
            occ[s] = True
        empty = occ.index(False)
        bins[min(10, empty*11//n)] += 1
    shares = [b/reps for b in bins]
    print("pollak_bins", [round(s, 4) for s in shares], "max", max(shares), flush=True)
    return shares

if __name__ == "__main__":
    sweep_n(); sweep_m(); displacement_scaling(); pollak_circle()
