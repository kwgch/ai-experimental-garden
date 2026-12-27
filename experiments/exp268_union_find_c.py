"""exp268: naive union-find depth coefficient vs c=m/n, and compression.
Follow-up of Uncertainty267. Centre: n,m,component frac; mean/median/max depth.
"""
import random, statistics, sys
sys.path.insert(0,"/home/hatch/workspace/experimental-garden/experiments")
from exp265_union_find import build, build_naive_fast, depths

def build_naive_compress(n,pairs):
    parent=list(range(n))
    def find(x):
        path=[]
        while parent[x]!=x:
            path.append(x); x=parent[x]
        for y in path: parent[y]=x
        return x
    for i,j in pairs:
        ri,rj=find(i),find(j)
        if ri!=rj: parent[ri]=rj
    return parent

def trial(n,m,rng,modes):
    pairs=[]
    for _ in range(m):
        i=rng.randrange(n); j=rng.randrange(n-1)
        if j>=i: j+=1
        pairs.append((i,j))
    out={}
    for mode in modes:
        if mode=="naive": parent=build_naive_fast(n,pairs)
        elif mode=="compress": parent=build_naive_compress(n,pairs)
        else: parent=build(n,pairs,mode)
        dep=depths(parent)
        out[mode]=(statistics.fmean(dep),statistics.median(dep),max(dep),
                   sum(1 for x in range(n) if parent[x]==x)/n)
    return out

def run(n=131072,trials=20,seed=268001):
    for frac in (0.75,1.5,3.0):
        rng=random.Random(seed+int(frac*100))
        modes=("naive","rank") if frac==3.0 else ("naive",)
        rows=[trial(n,int(frac*n),rng,modes) for _ in range(trials)]
        print(f"m/n={frac} n={n} trials={trials}")
        for mode in modes:
            md=[r[mode][0] for r in rows]; med=[r[mode][1] for r in rows]
            mx=[r[mode][2] for r in rows]; cf=[r[mode][3] for r in rows]
            print(f"  {mode}: mean_depth={statistics.fmean(md):.3f} SE={statistics.stdev(md)/len(md)**.5:.3f} coeff={statistics.fmean(md)/n:.5f} median_mean={statistics.fmean(med):.1f} max_mean={statistics.fmean(mx):.2f} comp_frac={statistics.fmean(cf):.4f}")
        if frac==3.0:
            ratios=[r["naive"][0]/r["rank"][0] for r in rows]
            print(f"  naive/rank ratio mean={statistics.fmean(ratios):.1f} median={statistics.median(ratios):.1f}")
    # compression at m=n, and smaller n robustness
    for n2,frac,modes,label in [(n,1.0,("compress",),"compress"),(32768,1.0,("naive",),"smalln")]:
        rng=random.Random(seed+777+len(label))
        rows=[trial(n2,int(frac*n2),rng,modes) for _ in range(trials)]
        mode=modes[0]; md=[r[mode][0] for r in rows]; mx=[r[mode][2] for r in rows]
        print(f"{label} m/n={frac} n={n2} trials={trials}")
        print(f"  {mode}: mean_depth={statistics.fmean(md):.3f} SE={statistics.stdev(md)/len(md)**.5:.3f} coeff={statistics.fmean(md)/n2:.5f} median_mean={statistics.fmean([r[mode][1] for r in rows]):.1f} max_mean={statistics.fmean(mx):.2f}")
    rng=random.Random(999268)
    rows=[trial(n,n,rng,("compress",)) for _ in range(trials)]
    print(f"altseed compress mean_depth={statistics.fmean([r['compress'][0] for r in rows]):.3f}")

if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="smoke": run(n=8192,trials=3)
    else: run()
