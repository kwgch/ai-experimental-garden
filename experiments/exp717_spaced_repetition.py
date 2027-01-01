"""Spaced repetition as transfer I (flat optimum) x L (selection).

Geometric review intervals summing to horizon H. Recall R=exp(-dt/S)
(or power-law 1/(1+dt/S)). Success multiplies stability S by 1+a(1-R),
failure by `fail`. Alternative mechanism: every review doubles S.
"""
import math, random, statistics

def intervals(r, H=180.0, K=7):
    raw = [r ** i for i in range(K)]
    scale = H / sum(raw)
    return [d * scale for d in raw]

def simulate(r, n=40000, seed=717, S0med=7.0, sigma=0.6, a=4.0, fail=0.7,
             H=180.0, K=7, kernel="exp", alt=False):
    rng = random.Random(seed)
    dts = intervals(r, H, K)
    finals, aucs, succ = [], [], []
    for _ in range(n):
        S = S0med * math.exp(sigma * rng.gauss(0.0, 1.0)) if sigma > 0 else S0med
        auc = 0.0
        ns = 0
        R = 0.0
        for i, dt in enumerate(dts):
            if kernel == "exp":
                R = math.exp(-dt / S)
                auc += S * (1.0 - R)
            else:
                R = 1.0 / (1.0 + dt / S)
                auc += S * math.log1p(dt / S)
            if i < K - 1:
                if alt:
                    S *= 2.0
                    ns += 1
                elif rng.random() < R:
                    S *= 1.0 + a * (1.0 - R)
                    ns += 1
                else:
                    S *= fail
        finals.append(R)
        aucs.append(auc / H)
        succ.append(ns)
    return finals, aucs, succ

def summarise(name, finals, aucs, succ):
    n = len(finals)
    mf = statistics.fmean(finals)
    ma = statistics.fmean(aucs)
    print(name,
          "final_mean", round(mf, 6),
          "se", round(statistics.pstdev(finals) / math.sqrt(n), 6),
          "final_median", round(statistics.median(finals), 6),
          "p_gt05", round(sum(f > 0.5 for f in finals) / n, 6),
          "auc_mean", round(ma, 6),
          "auc_median", round(statistics.median(aucs), 6),
          "succ_mean", round(statistics.fmean(succ), 4), flush=True)
    return mf, ma

def main():
    for r in (0.8, 1.0, 1.3, 1.6, 2.0, 2.5, 3.0):
        summarise(f"r{r}", *simulate(r, seed=717 + int(r * 10)))
    for r in (1.0, 2.0):
        summarise(f"alt_always_double_r{r}", *simulate(r, seed=730 + int(r), alt=True))
        summarise(f"power_kernel_r{r}", *simulate(r, seed=740 + int(r), kernel="power"))

if __name__ == "__main__":
    main()
