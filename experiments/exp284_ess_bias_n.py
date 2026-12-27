"""exp284: ESS estimator optimistic bias vs N (Uncertainty283).
logw ~ N(-d a^2/2, d a^2); true ESS/N = exp(-d a^2). ESS_est/N=(mean w)^2/mean(w^2)."""
import random, math, statistics, sys

def trial(rng,N,mu,sd):
    sw=0.0; sw2=0.0; mx=0.0
    g=rng.gauss
    for _ in range(N):
        w=math.exp(g(mu,sd)); w2=w*w
        sw+=w; sw2+=w2
        if w2>mx: mx=w2
    ess=(sw*sw/N)/sw2  # ESS/N
    return ess, mx/sw2

def run(d,a,N,reps,rng,label):
    mu=-d*a*a/2; sd=a*math.sqrt(d); true=math.exp(-d*a*a)
    ratios=[]; shares=[]
    for _ in range(reps):
        ess,share=trial(rng,N,mu,sd)
        ratios.append(ess/true); shares.append(share)
    ratios.sort(); shares.sort()
    med=statistics.median(ratios)
    q10=ratios[len(ratios)//10]; q90=ratios[9*len(ratios)//10]
    print(f"{label} d={d} a={a} N={N} reps={reps} ratio_median={med:.4f} ratio_mean={statistics.mean(ratios):.4f} q10={q10:.4f} q90={q90:.4f} maxshare_median={statistics.median(shares):.4f}",flush=True)
    return med

def main():
    seed=int(sys.argv[1]) if len(sys.argv)>1 else 284
    scale=float(sys.argv[2]) if len(sys.argv)>2 else 1.0
    rng=random.Random(seed)
    run(20,0.5,2000,int(2000*scale),rng,"main")
    run(20,0.5,20000,int(1000*scale),rng,"main")
    run(20,0.5,200000,int(300*scale),rng,"main")
    run(20,0.5,2000000,int(50*scale),rng,"main")
    run(40,0.5,200000,int(200*scale),rng,"robust")
    run(10,0.5,20000,int(500*scale),rng,"robust")

if __name__=="__main__":
    main()
