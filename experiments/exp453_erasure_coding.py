"""exp453: erasure-coding durability is set by stripe width at fixed overhead,
not by overhead alone; repair reads, degraded latency and rack placement are
the price. Alternatives: overhead determines durability / wider is always
better (m fixed) / correlation is a constant factor / heterogeneity hurts.
Mean/median/max separated for latency and time-to-loss (heavy tail)."""
import os, random, statistics
from math import comb

SCALE = float(os.environ.get("SCALE", "1"))

def ploss(k, m, p):
    n = k + m
    return sum(comb(n, i) * p**i * (1 - p)**(n - i) for i in range(m + 1, n + 1))

def ploss_het(ps, m):
    dp = [1.0]
    for p in ps:
        nd = [0.0] * (len(dp) + 1)
        for i, v in enumerate(dp):
            nd[i] += v * (1 - p); nd[i + 1] += v * p
        dp = nd
    return sum(dp[m + 1:])

def rack_loss(a, q=0.02, p=0.01, reps=200000, seed=45301):
    rng = random.Random(seed + a)
    n, racks = 12, 12 // a
    loss = 0
    for _ in range(reps):
        rf = [rng.random() < q for _ in range(racks)]
        failed = sum(1 for i in range(n) if rf[i // a] or rng.random() < p)
        if failed > 4:
            loss += 1
    return loss / reps

def mttdl(k=6, m=3, lam=0.01, mu=0.5, reps=4000, seed=45302):
    """Birth-death: i failed fragments; fail rate (n-i)lam, repair i*mu
    (parallel repair). Absorption at i=m+1. Returns loss times."""
    rng = random.Random(seed)
    n = k + m
    times = []
    for _ in range(reps):
        i, t = 0, 0.0
        while i <= m:
            birth, death = (n - i) * lam, i * mu
            t += rng.expovariate(birth + death)
            i += 1 if rng.random() < birth / (birth + death) else -1
            i = max(i, 0)
        times.append(t)
    return times

def main():
    reps = 200000 if SCALE >= 0.5 else 20000
    for p in (0.01, 0.05):
        for k, m in [(1,2),(2,1),(4,2),(6,3),(12,6),(16,8),(20,10),(8,2),(10,4),(32,8)]:
            print(f"loss p{p} k{k} m{m} overhead={(k+m)/k:.3f} ploss={ploss(k,m,p):.4e} "
                  f"anyfail={1-(1-p)**(k+m):.4f}", flush=True)
    for k in (8, 16, 32, 64):
        print(f"mfixed2 p0.01 k{k} overhead={(k+2)/k:.4f} ploss={ploss(k,2,0.01):.4e}", flush=True)
    # repair traffic: expected failures n*p per window, each repair reads k
    # fragments of size 1/k data units -> traffic = n*p data units.
    # LRC: local group of g=3 data +1 local parity; single failure repaired
    # from g fragments within group (reads g fragments of size 1/k).
    for k, m in [(1,2),(6,3),(12,6)]:
        print(f"repair k{k} m{m} reads_per_repair={k} traffic_p01={(k+m)*0.01:.3f} "
              f"traffic_per_stored={(k+m)*0.01/((k+m)/k):.4f}", flush=True)
    print(f"repair LRC k6 g3 reads_per_repair=3 traffic_p01={9*0.01*3/6:.3f}", flush=True)
    for a in (1, 2, 3, 4, 6):
        print(f"rack 8+4 a{a} q0.02 p0.01 loss={rack_loss(a, reps=reps):.6f} "
              f"se={(0.005*0.995/reps)**0.5:.6f}", flush=True)
    print(f"rack indep-equiv 8+4 p_eff0.0298 ploss={ploss(8,4,1-(1-0.02)*(1-0.01)):.4e}", flush=True)
    rng = random.Random(45303)
    lat_reps = 40000 if SCALE >= 0.5 else 4000
    for k in (1, 4, 8, 16, 32, 64):
        xs = [max(rng.expovariate(1) for _ in range(k)) for _ in range(lat_reps)]
        print(f"degraded_lat k{k} mean={statistics.mean(xs):.4f} med={statistics.median(xs):.4f} "
              f"Hk={sum(1/i for i in range(1,k+1)):.4f}", flush=True)
    print(f"het half.001/half.019 6+3 ploss={ploss_het([0.001]*5+[0.019]*4,3):.4e} "
          f"hom={ploss(6,3,0.01):.4e}", flush=True)
    print(f"het one p0.5 rest.001 6+3 ploss={ploss_het([0.5]+[0.001]*8,3):.4e}", flush=True)
    times = mttdl(reps=4000 if SCALE >= 0.5 else 400)
    print(f"mttdl 6+3 lam.01 mu.5 mean={statistics.mean(times):.1f} med={statistics.median(times):.1f} "
          f"ratio={statistics.mean(times)/statistics.median(times):.3f} "
          f"p90={sorted(times)[int(0.9*len(times))]:.1f}", flush=True)

if __name__ == "__main__":
    main()
