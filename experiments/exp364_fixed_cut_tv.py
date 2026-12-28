"""exp364: fixed-cut riffle exact TV via descent masks (Uncertainty363).

Fixed cut each riffle <=> inverse labels: k bits per card, each bit exactly
half ones, independent across bits. Deck sorted by label (stable).
For a deck pi with descent set D, P(pi) = Prob(label sequence along pi is
weakly increasing and strict at D). Label counts c_v (v=0..2^k-1) determine
boundary set B (cumulative sums); valid iff D subset of B and each bit sum
= n/2. Enumerate compositions c, count by B, superset-zeta to get P(D).
Binomial cut: P depends only on r=|D|+1: C(a+n-r,n)/a^n.
Perm counts by descent mask via inclusion-exclusion (Mobius).
"""
import math, random, statistics, sys
from collections import Counter

def descent_counts(n):
    m=n-1; N=1<<m; f=[0.0]*N
    fact=[math.factorial(i) for i in range(n+1)]
    for mask in range(N):
        prod=1; run=1
        for i in range(m):
            if mask>>i & 1:
                prod*=fact[run]; run=1
            else:
                run+=1
        prod*=fact[run]
        f[mask]=fact[n]/prod
    g=f[:]
    for i in range(m):
        step=1<<i
        for mask in range(N):
            if mask & step:
                g[mask]-=g[mask ^ step]
    return g

def compositions(n,a):
    if a==1:
        yield (n,); return
    for c in range(n+1):
        for rest in compositions(n-c,a-1):
            yield (c,)+rest

def exact_tv(n,k):
    g=descent_counts(n); a=2**k; m=n-1; N=1<<m
    cntB=[0]*N; total_assign=math.comb(n,n//2)**k
    # weight of a composition c: number of label assignments with those counts
    # = multinomial n!/prod c_v!  (assignments of labels to cards)
    fact=[math.factorial(i) for i in range(n+1)]
    ncomp=0
    for c in compositions(n,a):
        # bit balance
        ok=True
        for j in range(k):
            if sum(c[v] for v in range(a) if v>>j & 1)!=n//2:
                ok=False; break
        if not ok: continue
        ncomp+=1
        w=1  # each balanced composition = exactly one labeling consistent with a given pi
        bmask=0; pos=0
        for cv in c[:-1]:
            pos+=cv
            if 1<=pos<n: bmask|=1<<(pos-1)
        cntB[bmask]+=w
    # superset zeta: Pnum[D] = sum_{B superset D} cntB[B]
    P=cntB[:]
    for i in range(m):
        step=1<<i
        for mask in range(N):
            if not mask & step:
                P[mask]+=P[mask | step]
    uni=1.0/fact[n]; tv_f=tv_b=0.0; r_a_total=r_a_zero=0
    for mask,cnt in enumerate(g):
        if cnt<=0: continue
        r=bin(mask).count("1")+1
        pf=P[mask]/total_assign
        pb=math.comb(a+n-r,n)/(a**n) if r<=a else 0.0
        tv_f+=cnt*abs(pf-uni); tv_b+=cnt*abs(pb-uni)
        if r==a:
            r_a_total+=1
            if pf==0: r_a_zero+=1
    print(f"n={n} k={k} a={a} compositions_balanced={ncomp} TV_fixed={tv_f/2:.6f} TV_binom={tv_b/2:.6f} ratio={tv_f/tv_b:.4f} r_eq_a_masks={r_a_total} zero_frac={r_a_zero/max(r_a_total,1):.6f}",flush=True)
    return tv_f/2,tv_b/2

def riffle(deck,rng,fixed):
    n=len(deck); cut=n//2 if fixed else sum(1 for _ in range(n) if rng.random()<0.5)
    left,right=deck[:cut],deck[cut:]
    out=[]; li=ri=0
    while li<len(left) and ri<len(right):
        # GSR drop: proportional to remaining pile sizes (not uniform interleaving)
        if rng.random() < (len(left)-li)/(len(left)-li+len(right)-ri):
            out.append(left[li]); li+=1
        else:
            out.append(right[ri]); ri+=1
    return out+left[li:]+right[ri:]

def sim(scale):
    rng=random.Random(364002); reps=int(40000*scale)
    stats={}
    for name in ("fixed","binom","uniform","label_binom"):
        rs=[]; first=[]; deckdesc=[]
        for _ in range(reps):
            deck=list(range(52))
            if name=="uniform": rng.shuffle(deck)
            elif name=="label_binom":
                labels=[rng.randrange(128) for _ in range(52)]
                deck=sorted(range(52),key=lambda i:labels[i])
            else:
                for _ in range(7): deck=riffle(deck,rng,name=="fixed")
            pos=[0]*52
            for p,c in enumerate(deck): pos[c]=p
            desc=[1 if pos[i+1]<pos[i] else 0 for i in range(51)]
            rs.append(1+sum(desc)); first.append(sum(desc[:13]))
            deckdesc.append(1+sum(1 for i in range(51) if deck[i]>deck[i+1]))
        stats[name]=(rs,first)
        print(f"sim_{name} reps={reps} rising_pos_mean={statistics.mean(rs):.4f} rising_sd={statistics.pstdev(rs):.4f} rising_median={statistics.median(rs)} deck_descents_mean={statistics.mean(deckdesc):.4f} first13_desc_mean={statistics.mean(first):.4f}",flush=True)
    cu=Counter(stats["uniform"][1]); tvs={}
    for name in ("fixed","binom"):
        c=Counter(stats[name][1]); keys=set(c)|set(cu)
        tv=0.5*sum(abs(c.get(k,0)/reps-cu.get(k,0)/reps) for k in keys); tvs[name]=tv
        print(f"first13_TV_vs_uniform_{name}={tv:.5f}",flush=True)
    # rising distribution TV vs exact uniform (Eulerian via descent counts popcount)
    g=descent_counts(52) if False else None
    print(f"first13_TV_ratio_fixed_over_binom={tvs['fixed']/max(tvs['binom'],1e-9):.3f}",flush=True)

def one_riffle():
    n=52; c52=math.comb(52,26); fact=math.factorial(52)
    one_minus_fixed=c52/fact
    count_r_le2=1+(2**52-52-1)
    one_minus_binom=count_r_le2/fact
    print(f"one_riffle_n52 1minusTV_fixed={one_minus_fixed:.6e} 1minusTV_binom={one_minus_binom:.6e} ratio={one_minus_binom/one_minus_fixed:.4f} sqrt26pi={math.sqrt(26*math.pi):.4f}",flush=True)
    for sd in (2,5):
        ps={c:math.exp(-((c-26)**2)/(2*sd*sd)) for c in range(1,52)}
        tot=sum(ps.values()); ps={c:v/tot for c,v in ps.items()}
        s=min(sum(ps[c]/math.comb(52,c) for c in ps),1/fact)
        for d in range(1,52):
            cnt=math.comb(52,d)-1
            s+=cnt*min(ps[d]/math.comb(52,d),1/fact)
        print(f"one_riffle_cut_sd={sd} 1minusTV={s:.6e} ratio_vs_fixed={s/one_minus_fixed:.4f}",flush=True)

def main(scale=1.0):
    exact_tv(8,3)
    exact_tv(16,3)
    if scale>=0.5:
        exact_tv(20,3)
    one_riffle(); sim(scale)

if __name__=="__main__":
    main(float(sys.argv[1]) if len(sys.argv)>1 else 1.0)
