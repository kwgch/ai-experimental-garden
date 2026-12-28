"""exp363: Kendall tau / Spearman rho under independence, ties, Pearson alt."""
import math, random, statistics, sys

def tau_rho(y):
    n=len(y); conc=disc=0
    for i in range(n):
        yi=y[i]
        for j in range(i+1,n):
            if yi<y[j]: conc+=1
            elif yi>y[j]: disc+=1
    tau=(conc-disc)/(n*(n-1)/2)
    # spearman: y is permutation of 0..n-1, x ranks 0..n-1
    d2=sum((i-y[i])**2 for i in range(n))
    rho=1-6*d2/(n*(n*n-1))
    return tau,rho

def midranks(vals):
    order=sorted(range(len(vals)),key=lambda i:vals[i]); r=[0.0]*len(vals); i=0
    while i<len(vals):
        j=i
        while j+1<len(vals) and vals[order[j+1]]==vals[order[i]]: j+=1
        m=(i+j)/2
        for k in range(i,j+1): r[order[k]]=m
        i=j+1
    return r

def pearson(a,b):
    n=len(a); ma=sum(a)/n; mb=sum(b)/n
    num=sum((a[i]-ma)*(b[i]-mb) for i in range(n))
    den=math.sqrt(sum((v-ma)**2 for v in a)*sum((v-mb)**2 for v in b))
    return num/den if den else 0.0

def tau_b(y):
    n=len(y); conc=disc=tx=0
    for i in range(n):
        for j in range(i+1,n):
            if y[i]<y[j]: conc+=1
            elif y[i]>y[j]: disc+=1
            else: tx+=1
    tot=n*(n-1)/2
    return (conc-disc)/math.sqrt(tot*(tot-tx))

def sd(v): return statistics.pstdev(v)
def q(v,p):
    s=sorted(v); return s[min(len(s)-1,int(p*len(s)))]

def main(scale=1.0):
    rng=random.Random(363001)
    reps=int(20000*scale)
    for n in (100,20):
        taus=[];rhos=[]
        base=list(range(n))
        for _ in range(reps):
            y=base[:]; rng.shuffle(y); t,r=tau_rho(y); taus.append(t);rhos.append(r)
        print(f"n={n} reps={reps} tau_mean={statistics.mean(taus):.5f} tau_sd={sd(taus):.5f} tau_theory={math.sqrt(2*(2*n+5)/(9*n*(n-1))):.5f} rho_mean={statistics.mean(rhos):.5f} rho_sd={sd(rhos):.5f} rho_theory={1/math.sqrt(n-1):.5f} ratio={sd(rhos)/sd(taus):.4f} corr_tau_rho={pearson(taus,rhos):.4f} tau_q01={q(taus,0.01):.4f} tau_q99={q(taus,0.99):.4f} rho_q99={q(rhos,0.99):.4f}",flush=True)
    # ties: 5 levels x20, x distinct
    n=100; rhos=[];tbs=[];taus_raw=[]
    levels=[i//20 for i in range(n)]
    for _ in range(reps):
        y=levels[:]; rng.shuffle(y)
        rhos.append(pearson(list(range(n)),midranks(y))); tbs.append(tau_b(y))
    print(f"ties5 reps={reps} spearman_midrank_sd={sd(rhos):.5f} mean={statistics.mean(rhos):.5f} tau_b_sd={sd(tbs):.5f} mean={statistics.mean(tbs):.5f} tau_b_q99={q(tbs,0.99):.4f}",flush=True)
    # Pearson raw alternative
    for name,gen in [("exponential",lambda: rng.expovariate(1.0)),
                     ("pareto1.5",lambda: rng.paretovariate(1.5)),
                     ("normal",lambda: rng.gauss(0,1))]:
        rs=[]
        for _ in range(reps):
            a=[gen() for _ in range(100)]; b=[gen() for _ in range(100)]
            rs.append(pearson(a,b))
        print(f"pearson_{name} n=100 reps={reps} sd={sd(rs):.5f} mean={statistics.mean(rs):.5f} mean_abs={statistics.mean([abs(v) for v in rs]):.5f} abs_q99={q([abs(v) for v in rs],0.99):.4f} abs_max={max(abs(v) for v in rs):.4f}",flush=True)
    # dependence sanity: y = x rank + noise swap prob (known positive)
    taus=[]
    for _ in range(int(2000*scale)):
        y=list(range(100))
        for _ in range(200):
            i=rng.randrange(99); y[i],y[i+1]=y[i+1],y[i]
        taus.append(tau_rho(y)[0])
    print(f"dependence_adjacent_swaps200 tau_mean={statistics.mean(taus):.4f} sd={sd(taus):.4f}",flush=True)

if __name__=="__main__":
    main(float(sys.argv[1]) if len(sys.argv)>1 else 1.0)
