"""exp267: reservoir sampling replacements and final-set uniformity.
Centre check: stream length N, reservoir k, positions; mean/median/sd/SE
separated (replacement count bounded-ish, position mean reported with sd).
"""
import random, statistics, sys, math

def reservoir(N,k,rng,mode="correct"):
    res=list(range(1,k+1)); repl=0; last=0
    for i in range(k+1,N+1):
        if mode=="correct":
            if rng.random()<k/i:
                res[rng.randrange(k)]=i; repl+=1; last=i
        elif mode=="const":
            if rng.random()<k/N:
                res[rng.randrange(k)]=i; repl+=1; last=i
        else: raise ValueError(mode)
    return res,repl,last

def summ(vals,label):
    m=statistics.fmean(vals); sd=statistics.stdev(vals) if len(vals)>1 else 0
    print(f"  {label}: mean={m:.4f} SE={sd/len(vals)**.5:.4f} median={statistics.median(vals):.4f} sd={sd:.4f} min={min(vals):.4f} max={max(vals):.4f}")
    return m,sd

def run(N=100000,trials=2000,seed=267001):
    for k,mode,tr in [(100,"correct",trials),(1,"correct",trials),(1000,"correct",400),(100,"const",trials)]:
        rng=random.Random(seed+k+(0 if mode=="correct" else 999))
        repl=[]; first=[]; posmean=[]; last=[]
        for _ in range(tr):
            res,r,l=reservoir(N,k,rng,mode)
            repl.append(r); first.append(sum(1 for x in res if x<=N//2))
            posmean.append(statistics.fmean(res)/N); last.append(l/N if l else k/N)
        print(f"k={k} mode={mode} N={N} trials={tr} theory_repl={k*(sum(1/i for i in range(1,N+1))-sum(1/i for i in range(1,k+1))):.2f}")
        summ(repl,"replacements"); summ(first,"first_half_count"); summ(posmean,"pos_mean/N"); summ(last,"last_repl/N")
    # alt seed headline
    rng=random.Random(999267); repl=[reservoir(N,100,rng)[1] for _ in range(trials)]
    print(f"altseed k=100 replacements mean={statistics.fmean(repl):.4f} sd={statistics.stdev(repl):.4f}")

if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="smoke": run(N=10000,trials=50)
    else: run()
