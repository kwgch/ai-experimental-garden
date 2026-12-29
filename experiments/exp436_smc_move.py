"""exp436: SMC follow-up (Uncertainty435): correlated prior ESS,
tempering+MH move diversity, adaptive tempering stages, nonlinear obs."""
import math, random, statistics

def ess(ws):
    s = sum(ws); s2 = sum(w*w for w in ws)
    return s*s/s2/len(ws)

def boot_corr(rho, d=30, N=20000, reps=4, seed=436):
    rng = random.Random(seed)
    out = []
    sr, s1 = math.sqrt(rho), math.sqrt(1-rho)
    for _ in range(reps):
        ws = []
        for _ in range(N):
            z0 = rng.gauss(0,1)
            ll = 0.0
            for _ in range(d):
                x = sr*z0 + s1*rng.gauss(0,1)
                ll += -0.5*x*x
            ws.append(math.exp(ll))
        out.append(ess(ws))
    return statistics.median(out)

def boot_nonlin(d=20, N=50000, reps=4, seed=437):
    rng = random.Random(seed); out=[]
    for _ in range(reps):
        ws=[]
        for _ in range(N):
            ll=0.0
            for _ in range(d):
                x=rng.gauss(0,1); ll += -(1-x*x)**2/(2*0.25)
            ws.append(math.exp(ll))
        out.append(ess(ws))
    return statistics.median(out)

def temper(move, d=30, N=4000, K=10, seed=438):
    """prior N(0,I), lik y=0 sig1. Returns unique/N, accept rate, post mean MSE (true 0)."""
    rng = random.Random(seed)
    parts = [[rng.gauss(0,1) for _ in range(d)] for _ in range(N)]
    ids = list(range(N)); next_id = N
    acc = tot = 0
    for k in range(1, K+1):
        beta, prev = k/K, (k-1)/K
        ws = [math.exp(-(beta-prev)*0.5*sum(v*v for v in p)) for p in parts]
        s = sum(ws); cum=[]; a=0
        for w in ws: a+=w/s; cum.append(a)
        newp=[]; newids=[]
        for _ in range(N):
            u=rng.random(); lo,hi=0,N-1
            while lo<hi:
                mid=(lo+hi)//2
                if cum[mid]<u: lo=mid+1
                else: hi=mid
            newp.append(list(parts[lo])); newids.append(ids[lo])
        parts, ids = newp, newids
        if move:
            step=0.35
            for i in range(N):
                for _ in range(5):
                    prop=[v+rng.gauss(0,step) for v in parts[i]]
                    # log target beta: -0.5(1+beta)|x|^2
                    dl=-0.5*(1+beta)*(sum(v*v for v in prop)-sum(v*v for v in parts[i]))
                    tot+=1
                    if math.log(rng.random())<dl:
                        parts[i]=prop; ids[i]=next_id; next_id+=1; acc+=1
    uniq=len(set(ids))/N
    mse=statistics.mean((statistics.mean(p[i] for p in parts))**2 for i in range(d))
    return uniq, (acc/tot if tot else 0), mse

def adaptive_stages(d=30, N=20000, seed=439):
    rng=random.Random(seed)
    parts=[[rng.gauss(0,1) for _ in range(d)] for _ in range(N)]
    ll=[-0.5*sum(v*v for v in p) for p in parts]
    beta=0.0; stages=0
    while beta<1.0 and stages<50:
        # bisect db so ESS/N=0.8
        lo,hi=0.0,1.0-beta
        def e(db):
            m=max(db*v for v in ll)
            ws=[math.exp(db*v-m) for v in ll]; return ess(ws)
        if e(hi)>=0.8: db=hi
        else:
            for _ in range(40):
                mid=(lo+hi)/2
                if e(mid)>=0.8: lo=mid
                else: hi=mid
            db=lo
        beta+=db; stages+=1
        # resample + jitter approx by resampling only (ll carried)
        ws=[math.exp(db*v) for v in ll]; s=sum(ws)
        cum=[];a=0
        for w in ws: a+=w/s; cum.append(a)
        newll=[]
        for _ in range(N):
            u=rng.random(); lo2,hi2=0,N-1
            while lo2<hi2:
                mid=(lo2+hi2)//2
                if cum[mid]<u: lo2=mid+1
                else: hi2=mid
            newll.append(ll[lo2])
        ll=newll
    return stages

def main():
    for rho in (0.0,0.5,0.9,0.99):
        print(f"corr rho={rho} ESS/N={boot_corr(rho):.5f}")
    print(f"nonlin y=x^2 ESS/N={boot_nonlin():.3e}")
    for move in (False,True):
        us=[];acs=[];mses=[]
        for r in range(3):
            u,a,m=temper(move,seed=438+r); us.append(u);acs.append(a);mses.append(m)
            print(f"temper move={move} rep{r} unique/N={u:.3f} acc={a:.3f} mse={m:.3e}")
        print(f"temper move={move} median unique={statistics.median(us):.3f} mse={statistics.median(mses):.3e}")
    # bootstrap MSE baseline
    rng=random.Random(440); d=30;N=4000;mses=[]
    for r in range(3):
        parts=[[rng.gauss(0,1) for _ in range(d)] for _ in range(N)]
        ws=[math.exp(-0.5*sum(v*v for v in p)) for p in parts]; s=sum(ws)
        mses.append(statistics.mean((sum(w*p[i] for w,p in zip(ws,parts))/s)**2 for i in range(d)))
    print(f"bootstrap mse median={statistics.median(mses):.3e}")
    print(f"adaptive stages={adaptive_stages()}")

if __name__=="__main__":
    main()
