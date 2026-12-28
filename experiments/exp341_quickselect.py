"""exp341: Quickselect comparisons: constants, pivot rules, duplicates."""
import random, statistics, sys

def partition(a, lo, hi, pidx):
    # Lomuto, returns pivot index, comparisons = hi-lo
    a[pidx], a[hi] = a[hi], a[pidx]
    piv = a[hi]; i = lo
    for j in range(lo, hi):
        if a[j] < piv:
            a[i], a[j] = a[j], a[i]; i += 1
    a[i], a[hi] = a[hi], a[i]
    return i

def quickselect(a, k, rng, rule="random"):
    a = list(a); lo, hi = 0, len(a)-1; comp = 0
    while True:
        if lo >= hi: return a[lo], comp
        if rule == "random": pidx = rng.randrange(lo, hi+1)
        elif rule == "first": pidx = lo
        elif rule == "med3":
            cand = [lo, (lo+hi)//2, hi]
            pidx = sorted(cand, key=lambda i: a[i])[1]
            comp += 3
        comp += hi - lo
        p = partition(a, lo, hi, pidx)
        if p == k: return a[p], comp
        if k < p: hi = p - 1
        else: lo = p + 1

def mom_pivot_rank(a):
    meds = []
    for i in range(0, len(a), 5):
        g = sorted(a[i:i+5]); meds.append(g[len(g)//2])
    meds_sorted = sorted(meds); piv = meds_sorted[len(meds_sorted)//2]
    return piv, sum(1 for x in a if x < piv) / len(a)

def mom_select(a, k):
    # deterministic median-of-medians select, count comparisons roughly:
    # group sorts (<=10 per 5) + partition (n-1) per level, recursion on medians
    a = list(a); comp = 0
    while True:
        n = len(a)
        if n <= 5:
            comp += n*(n-1)//2
            return sorted(a)[k], comp
        meds = []
        for i in range(0, n, 5):
            g = a[i:i+5]; comp += len(g)*(len(g)-1)//2
            meds.append(sorted(g)[len(g)//2])
        piv, c = mom_select(meds, len(meds)//2); comp += c
        less = [x for x in a if x < piv]; eq = [x for x in a if x == piv]
        greater = [x for x in a if x > piv]; comp += n - 1
        if k < len(less): a = less
        elif k < len(less)+len(eq): return piv, comp
        else: k -= len(less)+len(eq); a = greater

def three_way_all_equal(n):
    # one 3-way partition of all-equal array: n-1 comparisons, done
    return n - 1

def run(scale=1.0, seed=341):
    rng = random.Random(seed)
    n = 10000; reps = int(2000*scale) or 20
    base = list(range(n))
    out = {}
    for name, k, rule in [("median", n//2, "random"), ("min", 0, "random"),
                          ("quartile", n//4, "random"), ("med3", n//2, "med3")]:
        comps = []
        for _ in range(reps):
            a = base[:]; rng.shuffle(a)
            v, c = quickselect(a, k, rng, rule)
            assert v == k
            comps.append(c)
        out[name] = comps
        print(f"{name}: mean/n={statistics.mean(comps)/n:.4f} sd/n={statistics.pstdev(comps)/n:.4f} "
              f"median/n={statistics.median(comps)/n:.4f} se_mean/n={statistics.pstdev(comps)/n/reps**0.5:.4f}")
    # n=1000 robustness
    comps = []
    for _ in range(reps):
        a = list(range(1000)); rng.shuffle(a)
        comps.append(quickselect(a, 500, rng)[1])
    print(f"median_n1000: mean/n={statistics.mean(comps)/1000:.4f}")
    # MoM pivot rank + comparisons
    ranks = []; mcomps = []
    for _ in range(max(20, int(200*scale))):
        a = base[:]; rng.shuffle(a)
        _, r = mom_pivot_rank(a); ranks.append(r)
        v, c = mom_select(a, n//2); assert v == n//2; mcomps.append(c)
    print(f"mom_rank: min={min(ranks):.4f} max={max(ranks):.4f} mean={statistics.mean(ranks):.4f}")
    print(f"mom_select: mean/n={statistics.mean(mcomps)/n:.4f} median/n={statistics.median(mcomps)/n:.4f}")
    # sorted first pivot
    n2 = 2000
    v, c = quickselect(list(range(n2)), n2//2, rng, "first")
    rand_med = statistics.mean(out["median"])/n*n2
    print(f"sorted_first: comp={c} quad={n2*(n2-1)//2} ratio_vs_random_scaled={c/rand_med:.1f}")
    # duplicates
    v, c2 = quickselect([7]*n2, n2//2, rng, "random")
    print(f"all_equal_2way: comp={c2} 3way={three_way_all_equal(n2)} ratio={c2/three_way_all_equal(n2):.1f}")
    print(f"med3_improvement_pct={(1-statistics.mean(out['med3'])/statistics.mean(out['median']))*100:.2f}")

if __name__ == "__main__":
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 341
    run(scale, seed)
