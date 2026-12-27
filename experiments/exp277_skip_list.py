"""exp277: skip list search cost vs p. Levels geometric, keys 0..n-1.
Steps = right advances + level drops during search for a random existing key."""
import random, statistics, sys, math

def build(heights):
    n=len(heights); maxh=max(heights)
    fwd=[None]*n
    last=[-1]*maxh
    head=[-1]*maxh
    for i,h in enumerate(heights):
        fwd[i]=[-1]*h
        for lev in range(h):
            if last[lev]==-1: head[lev]=i
            else: fwd[last[lev]][lev]=i
            last[lev]=i
    return head,fwd,maxh

def search(head,fwd,maxh,target):
    steps=0; cur=-1
    for lev in range(maxh-1,-1,-1):
        nxt=head[lev] if cur==-1 else fwd[cur][lev]
        while nxt!=-1 and nxt<target:
            steps+=1; cur=nxt; nxt=fwd[cur][lev]
        if lev>0: steps+=1  # drop
    return steps

def run(p,n,trials,searches,seed,sorted_insert=False):
    rng=random.Random(seed)
    maxhs=[]; allsteps=[]; pointers=[]
    for t in range(trials):
        heights=[]
        for _ in range(n):
            h=1
            while rng.random()<p and h<400: h+=1
            heights.append(h)
        if not sorted_insert:
            order=list(range(n)); rng.shuffle(order)
            assigned=[0]*n
            for idx,key in enumerate(order): assigned[key]=heights[idx]
            heights=assigned
        head,fwd,maxh=build(heights)
        maxhs.append(maxh); pointers.append(sum(heights))
        for _ in range(searches):
            allsteps.append(search(head,fwd,maxh,rng.randrange(n)))
    allsteps.sort()
    q=lambda f: allsteps[min(len(allsteps)-1,int(f*len(allsteps)))]
    return dict(p=p,n=n,maxh_mean=statistics.mean(maxhs),
                steps_mean=statistics.mean(allsteps),steps_sd=statistics.pstdev(allsteps),
                steps_median=statistics.median(allsteps),q99=q(0.99),
                pointers_per_n=statistics.mean(pointers)/n,
                se=statistics.pstdev(allsteps)/math.sqrt(len(allsteps)))

if __name__=="__main__":
    smoke="--smoke" in sys.argv
    n=10000 if smoke else 100000
    tr=3 if smoke else 30; se=200 if smoke else 1000
    for p,seed in [(0.5,1),(0.5,2),(0.25,3)]:
        print(run(p,n,tr,se,seed),flush=True)
    print("sorted",run(0.5,n,tr,se,4,sorted_insert=True),flush=True)
    print("shuffled-same-seedbase",run(0.5,n,tr,se,4,sorted_insert=False),flush=True)
    print(run(0.9,n,2 if smoke else 5,200 if smoke else 500,5),flush=True)
    print("log2n",math.log2(n))
