#!/usr/bin/env python3
"""exp521 transfer H x C: Deffuant bounded confidence vs HK synchronous.

Pairwise averaging: pick random pair, if |xi-xj|<eps move both by mu toward
each other. Cluster count vs 1/(2eps); consensus threshold vs HK (exp173).
"""
import bisect, json, math, random, statistics

def clusters(x, gap):
    xs = sorted(x); groups = [[xs[0]]]
    for v in xs[1:]:
        if v - groups[-1][-1] > gap: groups.append([v])
        else: groups[-1].append(v)
    return groups

def frozen(x, eps):
    g = clusters(x, eps / 2)
    if any(max(gr) - min(gr) > 1e-3 for gr in g): return False
    centers = [statistics.fmean(gr) for gr in g]
    return all(b - a > eps for a, b in zip(centers, centers[1:]))

def deffuant(n, eps, mu, rng, init=None, cap=None):
    x = init if init is not None else [rng.random() for _ in range(n)]
    cap = cap or 4000 * n
    t = 0
    while t < cap:
        for _ in range(5000):
            i = rng.randrange(n); j = rng.randrange(n)
            d = x[j] - x[i]
            if abs(d) < eps:
                x[i] += mu * d; x[j] -= mu * d
        t += 5000
        if frozen(x, eps): break
    g = clusters(x, eps / 2)
    centers = [statistics.fmean(gr) for gr in g]
    gaps = [b - a for a, b in zip(centers, centers[1:])]
    return dict(nclusters=len(g), maxshare=max(len(gr) for gr in g) / n,
                mingap=min(gaps) if gaps else None, t=t, x=x)

def hk(n, eps, rng, init=None):
    x = init if init is not None else [rng.random() for _ in range(n)]
    for _ in range(10000):
        order = sorted(range(n), key=lambda i: x[i]); xs = [x[i] for i in order]
        pref = [0.0]
        for v in xs: pref.append(pref[-1] + v)
        new = [0.0] * n
        for k, i in enumerate(order):
            lo = bisect.bisect_left(xs, xs[k] - eps); hi = bisect.bisect_right(xs, xs[k] + eps)
            new[i] = (pref[hi] - pref[lo]) / (hi - lo)
        if max(abs(a - b) for a, b in zip(new, x)) < 1e-9: x = new; break
        x = new
    g = clusters(x, eps / 2)
    return dict(nclusters=len(g), maxshare=max(len(gr) for gr in g) / n)

def summ(vals):
    m = statistics.fmean(vals)
    se = statistics.stdev(vals) / math.sqrt(len(vals)) if len(vals) > 1 else 0.0
    return dict(mean=m, se=se, median=statistics.median(vals), n=len(vals))

def main():
    reps = 32
    for eps in [0.05, 0.1, 0.2, 0.25, 0.3, 0.55]:
        rng = random.Random(521000 + int(eps * 1000))
        rs = [deffuant(400, eps, 0.5, rng) for _ in range(reps)]
        print(json.dumps(dict(cond=f"deffuant eps={eps}",
            clusters=summ([r["nclusters"] for r in rs]),
            consensus=summ([1.0 if r["nclusters"] == 1 else 0.0 for r in rs]),
            maxshare=summ([r["maxshare"] for r in rs]),
            t_med=statistics.median([r["t"] for r in rs]))), flush=True)
    rng = random.Random(521999)
    rs = [hk(400, 0.25, rng) for _ in range(reps)]
    print(json.dumps(dict(cond="hk eps=0.25", clusters=summ([r["nclusters"] for r in rs]),
        consensus=summ([1.0 if r["nclusters"] == 1 else 0.0 for r in rs]))), flush=True)
    rng = random.Random(521555)
    rs = [deffuant(400, 0.2, 0.5, rng, init=[rng.betavariate(0.5, 0.5) for _ in range(400)])
          for _ in range(reps)]
    print(json.dumps(dict(cond="deffuant beta eps=0.2", clusters=summ([r["nclusters"] for r in rs]),
        consensus=summ([1.0 if r["nclusters"] == 1 else 0.0 for r in rs]))), flush=True)

if __name__ == "__main__":
    main()
