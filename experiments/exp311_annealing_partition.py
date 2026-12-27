"""exp311: simulated annealing vs hill climbing / KK on number partitioning.
n=100, a~U(0,1), residue R=|sum s_i a_i|. Mean/median/log-scale separated."""
import os, random, math, heapq, statistics, bisect, time

SCALE = float(os.environ.get("SCALE", "1"))

def flip_hill(a, s):
    S = sum(si*ai for si, ai in zip(s, a)); n = len(a); improved = True
    while improved:
        improved = False
        for i in range(n):
            S2 = S - 2*s[i]*a[i]
            if abs(S2) < abs(S) - 1e-15:
                s[i] = -s[i]; S = S2; improved = True
    return S

def best_swap(a, s, S):
    P = sorted((a[i], i) for i in range(len(a)) if s[i] > 0)
    N = sorted((a[i], i) for i in range(len(a)) if s[i] < 0)
    Nv = [v for v, _ in N]; best = (abs(S), None)
    for p, i in P:
        target = p - S/2  # want q ~= p - S/2 so S-2p+2q ~= 0
        j = bisect.bisect_left(Nv, target)
        for jj in (j-1, j, j+1):
            if 0 <= jj < len(N):
                q, k = N[jj]; S2 = S - 2*p + 2*q
                if abs(S2) < best[0] - 1e-15:
                    best = (abs(S2), (i, k, S2))
    return best

def hill(a, s, swap=True):
    s = s[:]; S = flip_hill(a, s)
    if swap:
        while True:
            _, mv = best_swap(a, s, S)
            if mv is None: break
            i, k, S = mv; s[i] = -s[i]; s[k] = -s[k]; S = flip_hill(a, s)
    return abs(S)

def kk(a):
    h = [-x for x in a]; heapq.heapify(h)
    while len(h) > 1:
        x = -heapq.heappop(h); y = -heapq.heappop(h)
        heapq.heappush(h, -(x-y))
    return -h[0]

def anneal(a, rng, steps, T0, T1):
    n = len(a); s = [1 if rng.random() < 0.5 else -1 for _ in range(n)]
    S = sum(si*ai for si, ai in zip(s, a)); E = abs(S); best = E
    log_ratio = math.log(T1/T0)
    for t in range(steps):
        T = T0 * math.exp(log_ratio * t / max(1, steps-1)) if T0 != T1 else T0
        i = rng.randrange(n); S2 = S - 2*s[i]*a[i]; E2 = abs(S2)
        if E2 <= E or rng.random() < math.exp(-(E2-E)/T):
            s[i] = -s[i]; S, E = S2, E2
            if E < best: best = E
    return best

def anneal_swap(a, rng, steps, T0, T1):
    n = len(a); s = [1 if rng.random() < 0.5 else -1 for _ in range(n)]
    S = sum(si*ai for si, ai in zip(s, a)); E = abs(S); best = E
    log_ratio = math.log(T1/T0)
    for t in range(steps):
        T = T0 * math.exp(log_ratio * t / max(1, steps-1))
        i = rng.randrange(n); j = rng.randrange(n)
        if s[i] == s[j]:
            continue
        S2 = S - 2*s[i]*a[i] - 2*s[j]*a[j]; E2 = abs(S2)
        if E2 <= E or rng.random() < math.exp(-(E2-E)/T):
            s[i] = -s[i]; s[j] = -s[j]; S, E = S2, E2
            if E < best: best = E
    return best

def summ(name, xs):
    logs = [math.log10(max(x, 1e-300)) for x in xs]
    print(f"{name}: mean={statistics.mean(xs):.6g} median={statistics.median(xs):.6g} "
          f"q10={sorted(xs)[len(xs)//10]:.6g} q90={sorted(xs)[9*len(xs)//10]:.6g} "
          f"log10mean={statistics.mean(logs):.3f} log10sd={statistics.pstdev(logs):.3f} "
          f"log10SE={statistics.pstdev(logs)/math.sqrt(len(xs)):.3f} reps={len(xs)}", flush=True)
    return statistics.median(xs)

def main():
    t0 = time.time(); rng = random.Random(311)
    reps = max(4, int(40*SCALE)); steps = int(200000*SCALE) or 2000
    res = {k: [] for k in ["random","flip","swap","kk","sa","sa_fast","sa_const","restart","sa_hot","sa_swap"]}
    for r in range(reps):
        a = [rng.random() for _ in range(100)]
        s = [1 if rng.random() < 0.5 else -1 for _ in range(100)]
        res["random"].append(abs(sum(si*ai for si, ai in zip(s, a))))
        res["flip"].append(hill(a, s, swap=False))
        res["swap"].append(hill(a, s, swap=True))
        res["kk"].append(kk(a))
        res["sa"].append(anneal(a, rng, steps, 0.05, 1e-6))
        res["sa_fast"].append(anneal(a, rng, steps//10, 0.05, 1e-6))
        res["sa_const"].append(anneal(a, rng, steps, 0.01, 0.01))
        res["sa_hot"].append(anneal(a, rng, steps, 1.0, 1e-6))
        res["sa_swap"].append(anneal_swap(a, rng, steps, 0.05, 1e-6))
        best = min(hill(a, [1 if rng.random() < 0.5 else -1 for _ in range(100)], swap=True)
                   for _ in range(30))
        res["restart"].append(best)
        print(f"rep {r} done t={time.time()-t0:.1f}", flush=True)
    med = {k: summ(k, v) for k, v in res.items()}
    print(f"ratios median: swap/flip={med['swap']/med['flip']:.4g} sa/swap={med['sa']/med['swap']:.4g} "
          f"restart/sa={med['restart']/med['sa']:.4g} sa_fast/sa={med['sa_fast']/med['sa']:.4g} kk/swap={med['kk']/med['swap']:.4g}")
    # robustness n=200
    xs = []
    for r in range(max(3, reps//2)):
        a = [rng.random() for _ in range(200)]
        xs.append(anneal(a, rng, steps, 0.05, 1e-6))
    summ("sa_n200", xs)
    # robustness integer
    xs = []; hit = 0; reps_i = max(4, reps//2)
    for r in range(reps_i):
        a = [rng.randint(1, 1000) for _ in range(100)]
        v = anneal(a, rng, steps, 100.0, 0.05); xs.append(v); hit += (v <= 2)
    summ("sa_int", xs); print(f"sa_int_frac_le2={hit/reps_i:.3f}")
    print(f"elapsed={time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
