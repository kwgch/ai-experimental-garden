"""exp365: M/G/1 mean wait depends only on E[S^2] (Pollaczek-Khinchine),
but median/p99 depend on shape; Pareto alpha=1.5 breaks the mean;
nonpreemptive LIFO keeps the mean and fattens the tail."""
import math, random, statistics, sys
from collections import deque

def service(rng, kind):
    if kind == "det": return 1.0
    if kind == "exp": return rng.expovariate(1.0)
    if kind == "lognorm":  # mean1 var1: sigma2=ln2, mu=-ln2/2
        return rng.lognormvariate(-math.log(2)/2, math.sqrt(math.log(2)))
    if kind == "twopoint": return 0.0 if rng.random() < 0.5 else 2.0
    if kind == "pareto":  # alpha1.5 xm1/3 mean1 var inf
        return (1/3) * rng.random() ** (-1/1.5)
    raise ValueError(kind)

def fcfs(rho, kind, n, seed, warm=20000):
    rng = random.Random(seed); w = 0.0; waits = []
    for i in range(n + warm):
        if i >= warm: waits.append(w)
        w = max(0.0, w + service(rng, kind) - rng.expovariate(rho))
    return waits

def lifo(rho, n, seed, warm=20000):
    rng = random.Random(seed); total = n + warm
    arr=[]; t=0.0
    for _ in range(total):
        t += rng.expovariate(rho); arr.append(t)
    serv=[rng.expovariate(1.0) for _ in range(total)]
    stack=[]; i=0; served=0; free=0.0; waits=[]
    while served < total:
        if stack and (i>=total or free <= arr[i]):
            a,s = stack.pop()
            if served>=warm: waits.append(free-a)
            free += s; served+=1
        elif i<total:
            if free <= arr[i] and not stack:
                if served>=warm: waits.append(0.0)
                free = arr[i]+serv[i]; served+=1; i+=1
            else:
                stack.append((arr[i],serv[i])); i+=1
        else:
            a,s = stack.pop()
            if served>=warm: waits.append(free-a)
            free += s; served+=1
    return waits

def summ(name, waits):
    ws = sorted(waits); m = len(ws)
    q = lambda p: ws[min(m-1, int(p*m))]
    print(f"{name} n={m} mean={statistics.mean(ws):.4f} median={q(0.5):.4f} "
          f"p90={q(0.9):.4f} p99={q(0.99):.4f} p999={q(0.999):.4f} "
          f"max={ws[-1]:.2f} frac0={sum(1 for x in ws if x==0)/m:.4f}", flush=True)
    return statistics.mean(ws), q(0.5), q(0.99)

def main(scale=1.0):
    n = int(400000*scale); seeds = [365001, 365002, 365003] if scale >= 0.5 else [365001]
    for kind in ("exp", "det", "lognorm", "twopoint", "pareto"):
        allw = []
        for s in seeds:
            w = fcfs(0.8, kind, n, s); allw += w
            summ(f"rho0.8 {kind} seed{s}", w)
        summ(f"rho0.8 {kind} POOLED", allw)
        if kind == "pareto":
            h = len(allw)//2
            print(f"pareto mean_first_half={statistics.mean(allw[:h]):.4f} "
                  f"mean_second_half={statistics.mean(allw[h:]):.4f}", flush=True)
    for rho, kind in ((0.5, "exp"), (0.5, "det"), (0.9, "exp"), (0.9, "det")):
        allw = []
        for s in seeds: allw += fcfs(rho, kind, n, s+10)
        summ(f"rho{rho} {kind} POOLED", allw)
    allw = []
    for s in seeds:
        w = lifo(0.8, n//2, s); allw += w; summ(f"rho0.8 LIFO seed{s}", w)
    summ("rho0.8 LIFO POOLED", allw)
    print("theory rho0.8 MM mean4 median2.3500 p99 21.9101 MD mean2 "
          "lognorm/twopoint mean4 (PK E[S^2]=2)", flush=True)

if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 1.0)
