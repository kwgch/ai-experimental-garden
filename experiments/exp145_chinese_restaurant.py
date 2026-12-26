"""Exp145: Chinese restaurant process (Ewens sampling).
theta=1 partition = cycle lengths of a random permutation.
Anchors: E[tables]=H_n, Var=H_n-H_n^(2), E[#1-tables]=1,
P(largest>n/2)=sum_{k>n/2}1/k -> ln2, largest fraction -> PD(0,1) ~0.624.
Robustness: theta=2 sequential CRP.
"""
import bisect, math, random, statistics, sys, time

def perm_cycles(n, rng):
    p = list(range(n)); rng.shuffle(p)
    seen = bytearray(n); sizes = []
    for i in range(n):
        if not seen[i]:
            j, c = i, 0
            while not seen[j]:
                seen[j] = 1; j = p[j]; c += 1
            sizes.append(c)
    return sizes

def crp_sizes(n, theta, rng):
    sizes = []  # table sizes; cumulative via bisect on prefix rebuilt lazily
    # sequential with cumulative list maintained by insertion (tables ~20)
    cum = []
    for i in range(n):
        total = i + theta
        r = rng.random() * total
        if r >= i:  # new table (prob theta/(i+theta))
            sizes.append(1); cum.append((cum[-1] if cum else 0) + 1)
        else:
            k = bisect.bisect_right(cum, r)
            sizes[k] += 1
            for t in range(k, len(cum)):
                cum[t] += 1
    return sizes

def summarize(sizes, n):
    s = sorted(sizes, reverse=True)
    return dict(tables=len(s), largest=s[0]/n,
                second=(s[1]/n if len(s) > 1 else 0.0),
                singletons=sum(1 for x in s if x == 1),
                gt_half=1.0 if s[0] > n/2 else 0.0)

def run_perm(n=10000, reps=2000, seed=145001):
    rng = random.Random(seed)
    return [summarize(perm_cycles(n, rng), n) for _ in range(reps)]

def run_crp(n=10000, theta=2.0, reps=500, seed=145002):
    rng = random.Random(seed)
    return [summarize(crp_sizes(n, theta, rng), n) for _ in range(reps)]

def report(name, agg):
    parts = []
    for k in agg[0]:
        vals = [a[k] for a in agg]
        m = statistics.fmean(vals)
        se = statistics.pstdev(vals)/math.sqrt(len(vals))
        parts.append(f"{k}={m:.4f}(se{se:.4f},sd{statistics.pstdev(vals):.4f},"
                     f"med{statistics.median(vals):.4f})")
    print(name, " ".join(parts), flush=True)
    print(name, "p_no_singleton=",
          f"{sum(a['singletons']==0 for a in agg)/len(agg):.4f}", flush=True)

if __name__ == "__main__":
    t0 = time.time(); smoke = "--smoke" in sys.argv
    reps = 50 if smoke else 2000
    report(f"theta1 perm n=10000 reps={reps}", run_perm(reps=reps))
    if not smoke:
        report("theta1 altseed reps=800", run_perm(reps=800, seed=999145))
        report("theta2 crp n=10000 reps=500", run_crp())
    print(f"elapsed={time.time()-t0:.1f}s")
