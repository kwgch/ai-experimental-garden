"""exp594 follow-up: BE occupancy scaling n=m=100, alpha sweep."""
import random, statistics, math, bisect

def summarize(counts_list,m):
    empties=[sum(1 for c in cs if c==0) for cs in counts_list]
    pairs=[sum(c*(c-1)//2 for c in cs) for cs in counts_list]
    maxs=[max(cs) for cs in counts_list]
    return dict(empty_mean=round(statistics.mean(empties),3),
                empty_med=statistics.median(empties),
                empty_sd=round(statistics.pstdev(empties),3),
                pairs_mean=round(statistics.mean(pairs),3),
                max_mean=round(statistics.mean(maxs),3),
                max_med=statistics.median(maxs))

def dm_counts(rng,n,m,alpha):
    gs=[rng.gammavariate(alpha,1.0) for _ in range(m)]
    tot=sum(gs); cum=[]; s=0.0
    for g in gs: s+=g/tot; cum.append(s)
    cs=[0]*m
    for _ in range(n):
        cs[min(bisect.bisect_left(cum,rng.random()),m-1)]+=1
    return cs

def mb_counts(rng,n,m):
    cs=[0]*m
    for _ in range(n): cs[rng.randrange(m)]+=1
    return cs

def main():
    n=m=100; reps=8000
    rng=random.Random(594)
    print("MB   ", summarize([mb_counts(rng,n,m) for _ in range(reps)],m), flush=True)
    for alpha in (0.5,1.0,2.0,5.0,20.0):
        print(f"alpha{alpha}", summarize([dm_counts(rng,n,m,alpha) for _ in range(reps)],m), flush=True)

if __name__=="__main__":
    main()
