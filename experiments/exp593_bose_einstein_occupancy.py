"""exp593: Bose-Einstein (uniform compositions) vs Maxwell-Boltzmann occupancy.
n=m=20. BE via stars-and-bars; alternative mechanism Dirichlet(1)+iid;
robustness alpha=0.5/5 Dirichlet-multinomial."""
import random, statistics, math
from collections import Counter

def stats_from_counts(counts_list, m):
    empties=[sum(1 for c in cs if c==0) for cs in counts_list]
    pairs=[sum(c*(c-1)//2 for c in cs) for cs in counts_list]
    maxs=[max(cs) for cs in counts_list]
    ge5=sum(1 for cs in counts_list for c in cs if c>=5)/(len(counts_list)*m)
    return dict(empty_mean=statistics.mean(empties), empty_med=statistics.median(empties),
                empty_sd=statistics.pstdev(empties),
                empty_se=statistics.pstdev(empties)/math.sqrt(len(empties)),
                pairs_mean=statistics.mean(pairs), max_mean=statistics.mean(maxs),
                max_med=statistics.median(maxs), p_ge5=ge5)

def be_counts(rng,n,m):
    # stars and bars: choose m-1 bar positions among n+m-1
    bars=sorted(rng.sample(range(n+m-1),m-1))
    counts=[]; prev=-1
    for b in bars+[n+m-1]:
        counts.append(b-prev-1); prev=b
    return counts

def mb_counts(rng,n,m):
    cs=[0]*m
    for _ in range(n): cs[rng.randrange(m)]+=1
    return cs

def dm_counts(rng,n,m,alpha):
    # Dirichlet via gamma; then iid categorical by cumulative
    gs=[rng.gammavariate(alpha,1.0) for _ in range(m)]
    tot=sum(gs); cum=[]; s=0.0
    for g in gs: s+=g/tot; cum.append(s)
    cs=[0]*m
    import bisect
    for _ in range(n):
        cs[min(bisect.bisect_left(cum,rng.random()),m-1)]+=1
    return cs

def main():
    n=m=20; reps=20000
    rng=random.Random(593)
    be=[be_counts(rng,n,m) for _ in range(reps)]
    print("BE  ", stats_from_counts(be,m), flush=True)
    mb=[mb_counts(rng,n,m) for _ in range(reps)]
    print("MB  ", stats_from_counts(mb,m), flush=True)
    dm1=[dm_counts(rng,n,m,1.0) for _ in range(reps)]
    print("DMa1", stats_from_counts(dm1,m), flush=True)
    for alpha in (0.5,5.0):
        dm=[dm_counts(rng,n,m,alpha) for _ in range(reps)]
        print(f"DMa{alpha}", stats_from_counts(dm,m), flush=True)
    # independent seed check for headline
    rng2=random.Random(1593)
    be2=[be_counts(rng2,n,m) for _ in range(reps)]
    print("BE seed2 empty_mean", stats_from_counts(be2,m)["empty_mean"], flush=True)

if __name__=="__main__":
    main()
