"""exp391: Kingman coalescent height vs total branch length.

Backward genealogy of n sampled lineages: with k lineages, waiting time
T_k ~ Exp(rate C(k,2)) (time in units of N generations).
Height T = sum_k T_k, mean 2(1-1/n) -> 2, var sum 4/(k^2 (k-1)^2) -> ~1.16
(dominated by the last pair, T_2 ~ Exp(1)).
Total branch length L = sum_k k T_k, mean 2 H_{n-1} ~ 2 ln n,
var 4 sum_{j<n} 1/j^2 -> 2 pi^2/3 (constant in n).
Alternative mechanism: forward Yule pure-birth tree, height mean H_{n-1}.
Robustness: discrete Wright-Fisher ancestry (N=500, sample 50), height/N.
Centre check: n, reps explicit; mean/median/sd separated (right tail from
Exp(1) component: mean > median, P(T>4) ~ 5%).
"""
import math, os, random
from statistics import mean, median, pstdev

SCALE = float(os.environ.get("SCALE", "1"))

def theory(n):
    mean_t = 2 * (1 - 1 / n)
    sd_t = math.sqrt(sum(4 / (k * k * (k - 1) ** 2) for k in range(2, n + 1)))
    mean_l = 2 * sum(1 / j for j in range(1, n))
    sd_l = math.sqrt(4 * sum(1 / j ** 2 for j in range(1, n)))
    return mean_t, sd_t, mean_l, sd_l

def coalescent(n, reps, seed):
    rng = random.Random(seed)
    rates = [k * (k - 1) / 2 for k in range(2, n + 1)]  # k=2..n
    heights, lengths, shares, tail4 = [], [], [], 0
    for _ in range(reps):
        t = l = t2 = 0.0
        for idx, rate in enumerate(rates):
            w = rng.expovariate(rate)
            if idx == 0:
                t2 = w
            t += w
            l += (idx + 2) * w
        heights.append(t); lengths.append(l); shares.append(t2 / t)
        tail4 += t > 4
    return heights, lengths, shares, tail4 / reps

def yule(n, reps, seed):
    rng = random.Random(seed)
    heights = []
    for _ in range(reps):
        heights.append(sum(rng.expovariate(k) for k in range(1, n)))
    return heights

def wright_fisher(N, n, reps, seed):
    """Backward WF: each lineage picks a uniform parent each generation."""
    rng = random.Random(seed)
    heights = []
    for _ in range(reps):
        lineages = n
        gens = 0
        while lineages > 1:
            parents = {rng.randrange(N) for _ in range(lineages)}
            lineages = len(parents)
            gens += 1
        heights.append(gens / N)
    return heights

def main():
    for n, reps in ((100, 50000), (1000, 8000)):
        reps = max(200, int(reps * SCALE))
        h, l, sh, tail = coalescent(n, reps, seed=391000 + n)
        mt, st, ml, sl = theory(n)
        print(f"coalescent n={n} reps={reps} T_mean={mean(h):.4f}(theory{mt:.4f},"
              f"SE{pstdev(h)/math.sqrt(reps):.4f}) T_med={median(h):.4f} "
              f"T_sd={pstdev(h):.4f}(theory{st:.4f}) P(T>4)={tail:.4f} "
              f"L_mean={mean(l):.4f}(theory{ml:.4f}) L_med={median(l):.4f} "
              f"L_sd={pstdev(l):.4f}(theory{sl:.4f}) shareT2={mean(sh):.4f}",
              flush=True)
    for n, reps in ((100, 20000), (1000, 8000)):
        reps = max(200, int(reps * SCALE))
        h = yule(n, reps, seed=392000 + n)
        print(f"yule n={n} reps={reps} T_mean={mean(h):.4f} "
              f"(theory{sum(1/k for k in range(1,n)):.4f}) T_med={median(h):.4f} "
              f"T_sd={pstdev(h):.4f}", flush=True)
    reps = max(100, int(4000 * SCALE))
    h = wright_fisher(500, 50, reps, seed=393000)
    print(f"wright_fisher N=500 n=50 reps={reps} T/N_mean={mean(h):.4f} "
          f"(kingman{2*(1-1/50):.4f},SE{pstdev(h)/math.sqrt(reps):.4f}) "
          f"T/N_med={median(h):.4f} T/N_sd={pstdev(h):.4f}", flush=True)

if __name__ == "__main__":
    main()
