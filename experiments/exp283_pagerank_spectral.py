"""exp283: PageRank power iteration rate = d*lambda2 ? cycle vs random regular vs complete vs directed."""
import random, math, statistics, sys

def cycle_adj(n):
    return [[(i-1)%n,(i+1)%n] for i in range(n)]

def random_regular(n,deg,rng):
    # stub pairing with rejection of self/multi edges; restart whole pairing on failure
    while True:
        stubs=[i for i in range(n) for _ in range(deg)]
        rng.shuffle(stubs)
        adj=[set() for _ in range(n)]; ok=True
        for a,b in zip(stubs[0::2],stubs[1::2]):
            if a==b or b in adj[a]: ok=False; break
            adj[a].add(b); adj[b].add(a)
        if ok: return [sorted(s) for s in adj]

def directed_random(n,outdeg,rng):
    # adj_in[j] = list of i with edge i->j ; each i picks outdeg distinct targets != i
    adj_in=[[] for _ in range(n)]
    for i in range(n):
        targets=set()
        while len(targets)<outdeg:
            t=rng.randrange(n)
            if t!=i: targets.add(t)
        for t in targets: adj_in[t].append(i)
    return adj_in

def pagerank_run(adj_in,outdeg,d,x_star=None,tol=1e-10,maxiter=6000):
    """adj_in: in-neighbors; outdeg: list or scalar. teleport uniform. start e0.
    Returns dict iterations to L1<tol (if x_star given), L2 error ratios, diff ratios."""
    n=len(adj_in)
    if isinstance(outdeg,int): outdeg=[outdeg]*n
    x=[0.0]*n; x[0]=1.0
    prev_err=None; prev_diff=None
    err_ratios={}; diff_ratios={}; iters=None; l1_hist={}
    for k in range(1,maxiter+1):
        y=[(1-d)/n]*n
        for j in range(n):
            s=0.0
            for i in adj_in[j]: s+=x[i]/outdeg[i]
            y[j]+=d*s
        diff=math.sqrt(sum((y[i]-x[i])**2 for i in range(n)))
        if prev_diff: diff_ratios[k]=diff/prev_diff
        prev_diff=diff
        x=y
        if x_star is not None:
            err=math.sqrt(sum((x[i]-x_star[i])**2 for i in range(n)))
            l1=sum(abs(x[i]-x_star[i]) for i in range(n))
            l1_hist[k]=l1
            if prev_err: err_ratios[k]=err/prev_err
            prev_err=err
            if l1<tol and iters is None:
                iters=k; break
        else:
            if diff<1e-13 and k>80: break
    return {"iters":iters,"err_ratios":err_ratios,"diff_ratios":diff_ratios,"l1_hist":l1_hist,"x":x}

def avg(dct,lo,hi):
    v=[dct[k] for k in range(lo,hi+1) if k in dct]
    return statistics.mean(v) if v else float('nan')

def main():
    seed=int(sys.argv[1]) if len(sys.argv)>1 else 283
    rng=random.Random(seed); n=2000; uniform=[1/n]*n
    cyc=cycle_adj(n)
    for d in (0.5,0.85,0.95,0.99):
        r=pagerank_run(cyc,2,d,uniform)
        print(f"cycle d={d} iters={r['iters']} err_ratio80_120={avg(r['err_ratios'],80,120):.5f} err_ratio30_60={avg(r['err_ratios'],30,60):.5f} diff_ratio30_60={avg(r['diff_ratios'],30,60):.5f}",flush=True)
    for trial in range(3):
        reg=random_regular(n,6,rng)
        for d in (0.85,0.99):
            r=pagerank_run(reg,6,d,uniform)
            print(f"rand6reg trial{trial} d={d} iters={r['iters']} err_ratio40_80={avg(r['err_ratios'],40,80):.5f} err_ratio15_35={avg(r['err_ratios'],15,35):.5f}",flush=True)
    # complete graph: P x = (sum - x_i)/(n-1); emulate via formula iteration
    x=[0.0]*n; x[0]=1.0; d=0.85
    for k in range(1,10):
        s=sum(x); x=[(1-d)/n + d*(s-x[i])/(n-1) for i in range(n)]
        l1=sum(abs(v-1/n) for v in x)
        print(f"complete k={k} L1={l1:.3e}",flush=True)
        if l1<1e-10: print(f"complete iters={k}"); break
    # directed random outdeg3: stationary unknown; use diff ratios + long run reference
    for trial in range(3):
        adj=directed_random(n,3,rng)
        r=pagerank_run(adj,3,0.85,None)
        print(f"directed3 trial{trial} diff_ratio30_60={avg(r['diff_ratios'],30,60):.5f} diff_ratio15_30={avg(r['diff_ratios'],15,30):.5f} xmax={max(r['x']):.5f} xmin={min(r['x']):.5f} xmean={statistics.mean(r['x']):.6f}",flush=True)
    # robustness: barbell-like two cycles joined by 2 bridges (lambda2 near 1, degree mostly 2)
    adj=[set(s) for s in cycle_adj(n)]
    # remove cycle edges crossing halves, add bridges 0-1000, 500-1500 keeping degree 2? simpler: two cycles + bridge edges (deg3 at 4 nodes)
    adj=[set() for _ in range(n)]
    for base in (0,n//2):
        for i in range(n//2):
            a=base+i; b=base+(i+1)%(n//2); adj[a].add(b); adj[b].add(a)
    adj[0].add(n//2); adj[n//2].add(0)
    adjl=[sorted(s) for s in adj]; outdeg=[len(s) for s in adjl]
    # stationary of Google matrix not uniform (degrees differ); diff ratio only
    r=pagerank_run(adjl,outdeg,0.85,None)
    print(f"two_cycles_bridge diff_ratio30_60={avg(r['diff_ratios'],30,60):.5f} diff_ratio80_120={avg(r['diff_ratios'],80,120):.5f}",flush=True)

if __name__=="__main__":
    main()
