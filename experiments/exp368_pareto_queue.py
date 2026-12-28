"""exp368 (Uncertainty367): Pareto alpha=2.5 M/G/1 wait: PK mean 3.6
(below exponential's 4) but power tail should cross over by p999
(subexponential approx P(W>x)=0.744 x^-1.5 -> p99~17.7, p999~82).
Alpha=1.5 median seed-stability at longer length. LIFO p99 ratio vs rho.
"""
import math, random, statistics, sys
sys.path.insert(0, "/home/hatch/workspace/experimental-garden/experiments")
from exp365_queue_pk import lifo, summ

def fcfs_pareto(rho, alpha, n, seed, warm=20000):
    xm = (alpha - 1) / alpha  # mean 1
    rng = random.Random(seed); w = 0.0; waits = []
    for i in range(n + warm):
        if i >= warm: waits.append(w)
        s = xm * rng.random() ** (-1.0 / alpha)
        w = max(0.0, w + s - rng.expovariate(rho))
    return waits

def fcfs_exp(rho, n, seed, warm=20000):
    rng = random.Random(seed); w = 0.0; waits = []
    for i in range(n + warm):
        if i >= warm: waits.append(w)
        w = max(0.0, w + rng.expovariate(1.0) - rng.expovariate(rho))
    return waits

def quantiles(waits):
    ws = sorted(waits); m = len(ws)
    q = lambda p: ws[min(m - 1, int(p * m))]
    return statistics.mean(ws), q(0.5), q(0.99), q(0.999)

def main(scale=1.0):
    n = int(400000 * scale); seeds = [368001, 368002, 368003] if scale >= 0.5 else [368001]
    for alpha in (2.5,):
        allw = []
        for s in seeds:
            w = fcfs_pareto(0.8, alpha, n, s); allw += w
            summ(f"rho0.8 pareto{alpha} seed{s}", w)
        summ(f"rho0.8 pareto{alpha} POOLED", allw)
    allw = []
    for s in seeds:
        w = fcfs_exp(0.8, n, s); allw += w
    summ("rho0.8 exp POOLED", allw)
    # alpha1.5 median stability
    meds = []; allw = []
    for s in seeds:
        w = fcfs_pareto(0.8, 1.5, n, s + 50); allw += w
        meds.append(quantiles(w)[1]); summ(f"rho0.8 pareto1.5 seed{s+50}", w)
    summ("rho0.8 pareto1.5 POOLED", allw)
    print(f"pareto1.5 seed_medians={[round(x,3) for x in meds]} "
          f"max_min_ratio={max(meds)/min(meds):.3f}", flush=True)
    for rho in (0.5, 0.8, 0.9):
        lw, fw = [], []
        for s in seeds:
            lw += lifo(rho, n // 2, s + 90)
            fw += fcfs_exp(rho, n // 2, s + 90)
        lm, lmed, lp99, _ = quantiles(lw); fm, fmed, fp99, _ = quantiles(fw)
        print(f"rho{rho} LIFO mean={lm:.4f} median={lmed:.4f} p99={lp99:.4f} | "
              f"FCFS mean={fm:.4f} median={fmed:.4f} p99={fp99:.4f} | "
              f"p99_ratio={lp99/fp99:.3f} mean_ratio={lm/fm:.4f} "
              f"median_ratio={(lmed/fmed if fmed>0 else float('nan')):.4f}", flush=True)
    print("theory pareto2.5 PKmean3.6 tail p99~17.7 p999~82; exp mean4 median2.35 p99 21.91 p999 33.42", flush=True)

if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 1.0)
