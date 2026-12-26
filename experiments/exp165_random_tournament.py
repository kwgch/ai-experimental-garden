"""exp165: random tournament - cycles, kings, Hamiltonian paths, BT robustness.
Alternative: transitive tournament (0 cycles, max=100, 1 king).
Position count: n=101 nodes, C(101,3) triples. Summaries: mean/median/RMS separated.
"""
import itertools, math
import numpy as np

def stats_from_adj(A):
    n = len(A); out = A.sum(1)
    # cycles via score identity: #transitive triples = sum C(out_i,2)
    trans = int(sum(int(d)*(int(d)-1)//2 for d in out))
    cycles = n*(n-1)*(n-2)//6 - trans
    reach2 = (A.astype(int) @ A.astype(int)) > 0
    kings = int(np.sum(np.all(A | reach2 | np.eye(n, dtype=bool), axis=1)))
    rms = float(np.sqrt(np.mean((out - out.mean())**2)))
    return cycles, int(out.max()), kings/n, rms

def run_uniform(n, trials, seed):
    rng = np.random.default_rng(seed); rows=[]
    iu = np.triu_indices(n,1)
    for _ in range(trials):
        A = np.zeros((n,n), bool)
        w = rng.random(len(iu[0])) < 0.5
        A[iu[0][w], iu[1][w]] = True
        A[iu[1][~w], iu[0][~w]] = True
        rows.append(stats_from_adj(A))
    return np.array(rows, float)

def run_bt(n, trials, seed):
    rng = np.random.default_rng(seed); rows=[]; cond=0
    iu = np.triu_indices(n,1)
    for _ in range(trials):
        th = rng.normal(0,1,n)
        p = 1/(1+np.exp(-(th[iu[0]]-th[iu[1]])))
        A = np.zeros((n,n), bool); w = rng.random(len(p)) < p
        A[iu[0][w], iu[1][w]] = True; A[iu[1][~w], iu[0][~w]] = True
        c,m,k,r = stats_from_adj(A)
        rows.append((c/(n*(n-1)*(n-2)/6), m, k, r))
        cond += int(A.sum(1).max() == n-1)
    return np.array(rows,float), cond/trials

def hp_count(A):
    n=len(A); dp=np.zeros((1<<n,n)); dp[1<<np.arange(n),np.arange(n)]=1
    for mask in range(1<<n):
        for last in range(n):
            v=dp[mask,last]
            if v==0 or not (mask>>last)&1: continue
            nxt=[j for j in range(n) if not (mask>>j)&1 and A[last,j]]
            for j in nxt: dp[mask|(1<<j),j]+=v
    return dp[(1<<n)-1].sum()

def main():
    for label, trials, seed in [("main",2000,16501),("altseed",800,16502)]:
        r = run_uniform(101, trials, seed)
        names=["cycles","max_out","king_frac","rms_dev"]
        for i,nm in enumerate(names):
            print(f"uniform101 {label} {nm}: mean={r[:,i].mean():.4f} se={r[:,i].std(ddof=1)/math.sqrt(trials):.4f} median={np.median(r[:,i]):.4f} sd={r[:,i].std(ddof=1):.4f}")
    rng=np.random.default_rng(16503); counts=[]
    for _ in range(300):
        n=15; A=np.zeros((n,n),bool); iu=np.triu_indices(n,1)
        w=rng.random(len(iu[0]))<0.5
        A[iu[0][w],iu[1][w]]=True; A[iu[1][~w],iu[0][~w]]=True
        counts.append(hp_count(A))
    counts=np.array(counts); exact=math.factorial(15)/2**14
    print(f"hp15: mean={counts.mean():.1f} exact_mean={exact:.1f} median={np.median(counts):.1f} median/mean_exact={np.median(counts)/exact:.4f} mean/exact={counts.mean()/exact:.4f} min={counts.min():.0f} q90={np.quantile(counts,0.9):.1f}")
    for label,trials,seed in [("main",1000,16504),("altseed",400,16505)]:
        r,cond = run_bt(101,trials,seed)
        print(f"BT101 {label}: cycle_frac mean={r[:,0].mean():.4f} se={r[:,0].std(ddof=1)/math.sqrt(trials):.4f} max_out mean={r[:,1].mean():.3f} se={r[:,1].std(ddof=1)/math.sqrt(trials):.3f} king_frac={r[:,2].mean():.4f} condorcet_prob={cond:.4f}")

if __name__=="__main__":
    main()
