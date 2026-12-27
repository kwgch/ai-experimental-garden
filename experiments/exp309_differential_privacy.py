"""exp309: differential privacy mechanisms, composition, clipping, post-processing."""
import math, os, random, statistics

SCALE = float(os.environ.get("SCALE", "1"))

def laplace(rng, scale):
    return rng.expovariate(1.0/scale) * (1 if rng.random() < 0.5 else -1)

def main():
    rng = random.Random(int(os.environ.get("SEED","309")))
    n = int(400000*SCALE)
    # Q1 Laplace vs Gaussian
    lap = [laplace(rng, 1.0) for _ in range(n)]
    sigma = math.sqrt(2*math.log(1.25/1e-5))
    gau = [rng.gauss(0, sigma) for _ in range(n)]
    print(f"Q1 lap_mae={statistics.fmean(abs(x) for x in lap):.4f} lap_tail10={sum(abs(x)>10 for x in lap)/n:.2e} "
          f"gauss_sigma={sigma:.4f} gauss_mae={statistics.fmean(abs(x) for x in gau):.4f} gauss_tail10={sum(abs(x)>10 for x in gau)/n:.4f}")
    # Q2 averaging attack vs budget split (100 releases)
    reps = int(4000*SCALE)
    avg_each = [statistics.fmean(laplace(rng, 1.0) for _ in range(100)) for _ in range(reps)]
    avg_split = [statistics.fmean(laplace(rng, 100.0) for _ in range(100)) for _ in range(reps)]
    print(f"Q2 avg_sd_each_eps1={statistics.pstdev(avg_each):.4f} avg_sd_split_eps1={statistics.pstdev(avg_split):.4f} single_sd={math.sqrt(2):.4f}")
    # Q3 group privacy: shift g, midpoint threshold
    for g in (1, 10):
        err = sum((laplace(rng, 1.0) > g/2) for _ in range(n//2))/ (n//2)
        print(f"Q3 group{g} err={err:.5f} theory={0.5*math.exp(-g/2):.5f}")
    # Q4 clipping lognormal mean, n=100 eps=0.5
    datasets = [[math.exp(rng.gauss(0,1)) for _ in range(100)] for _ in range(int(3000*SCALE))]
    true_mean = math.exp(0.5)
    for C in (2,3,5,8,12,20,50):
        errs=[]; biases=[]
        for ds in datasets:
            clipped = statistics.fmean(min(x,C) for x in ds)
            est = clipped + laplace(rng, C/(100*0.5))
            errs.append(est-true_mean); biases.append(clipped-true_mean)
        rmse = math.sqrt(statistics.fmean(e*e for e in errs))
        print(f"Q4 C={C} bias={statistics.fmean(biases):.4f} rmse={rmse:.4f} noise_sd={math.sqrt(2)*C/50:.4f}")
    # Q5 randomized response
    for eps in (1.0, 0.1):
        flip = 1/(1+math.exp(eps))
        ests=[]
        for _ in range(int(4000*SCALE)):
            # true half ones; reported ones ~ Bin(500,1-flip)+Bin(500,flip)
            if hasattr(rng, "binomialvariate"):
                rep = rng.binomialvariate(500, 1-flip) + rng.binomialvariate(500, flip)
            else:
                rep = sum(rng.random() > flip for _ in range(500)) + sum(rng.random() < flip for _ in range(500))
            ests.append((rep/1000 - flip)/(1-2*flip))
        print(f"Q5 eps={eps} flip={flip:.4f} se={statistics.pstdev(ests):.4f} mean={statistics.fmean(ests):.4f}")
    # Q6 composition: 100 queries eps0=0.1 (scale10), sum distinguishing shift100
    reps6 = int(6000*SCALE)
    sums0 = [sum(laplace(rng, 10.0) for _ in range(100)) for _ in range(reps6)]
    sums1 = [100 + sum(laplace(rng, 10.0) for _ in range(100)) for _ in range(reps6)]
    # AUC via ranks
    pairs = sorted([(s,0) for s in sums0]+[(s,1) for s in sums1])
    rank_sum1 = sum(i+1 for i,(_,lab) in enumerate(pairs) if lab==1)
    auc = (rank_sum1 - reps6*(reps6+1)/2)/(reps6*reps6)
    adv = math.sqrt(2*100*math.log(1/1e-5))*0.1 + 100*0.1*(math.exp(0.1)-1)
    print(f"Q6 basic_eps=10 advanced_eps={adv:.3f} auc={auc:.4f} sum_sd={statistics.pstdev(sums0):.2f}")
    # Q7 small count post-processing
    for eps in (0.1, 1.0):
        vals = [5 + laplace(rng, 1/eps) for _ in range(n//2)]
        neg = sum(v < 0 for v in vals)/len(vals)
        clipped_mean = statistics.fmean(max(v,0.0) for v in vals)
        print(f"Q7 eps={eps} neg_rate={neg:.5f} clipped_bias={clipped_mean-5:.4f}")

if __name__ == "__main__":
    main()
