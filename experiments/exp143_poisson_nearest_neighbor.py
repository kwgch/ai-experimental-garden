"""Exp143: nearest-neighbour graph of Poisson points on a torus.

Theory anchors (density lambda, scaled by sqrt(N) on unit torus):
  d1 mean -> 1/2, median -> sqrt(ln2/pi)=0.4697
  R=d2/d1: P(R>r)=1/r^2 (r>=1), median sqrt2, mean 2 (heavy tail)
  mutual NN fraction -> constant ~0.62 (locality), indegree mean 1, max<=6
Robustness: jittered lattice, and 1D Poisson on a circle.
"""
import math, random, statistics, sys, time

def torus_dist2(a, b):
    dx = abs(a[0]-b[0]); dx = min(dx, 1-dx)
    dy = abs(a[1]-b[1]); dy = min(dy, 1-dy)
    return dx*dx + dy*dy

def nn_brute(pts):
    out = []
    for i, p in enumerate(pts):
        best = sorted((torus_dist2(p, q), j) for j, q in enumerate(pts) if j != i)
        out.append((math.sqrt(best[0][0]), math.sqrt(best[1][0]), best[0][1]))
    return out

def nn_grid(pts, cells=50):
    s = 1.0 / cells
    buckets = {}
    for j, (x, y) in enumerate(pts):
        buckets.setdefault((int(x*cells) % cells, int(y*cells) % cells), []).append(j)
    out = []
    for i, p in enumerate(pts):
        cx, cy = int(p[0]*cells) % cells, int(p[1]*cells) % cells
        cand = []  # (dist2, j)
        ring = 0
        while True:
            for gx in range(cx-ring, cx+ring+1):
                for gy in range(cy-ring, cy+ring+1):
                    if max(abs(gx-cx), abs(gy-cy)) != ring:
                        continue
                    for j in buckets.get((gx % cells, gy % cells), ()):
                        if j != i:
                            cand.append((torus_dist2(p, pts[j]), j))
            # unexplored cells are at Chebyshev distance >= ring+1 cells,
            # so any unexplored point is >= ring*s away in one coordinate
            # (conservative bound); stop once 2nd best beats that bound.
            if len(cand) >= 2:
                cand.sort()
                if cand[1][0] < (ring*s)**2:
                    break
            ring += 1
            if ring > cells:  # fallback, should not happen
                cand.sort(); break
        cand.sort()
        # dedupe in case wrap revisited a bucket (ring < cells/2 normally)
        seen, uniq = set(), []
        for d2, j in cand:
            if j not in seen:
                seen.add(j); uniq.append((d2, j))
        out.append((math.sqrt(uniq[0][0]), math.sqrt(uniq[1][0]), uniq[0][1]))
    return out

def summarize(nn, n, scale):
    d1 = [scale*a for a, b, j in nn]
    ratio = [b/a for a, b, j in nn]
    indeg = [0]*n
    for a, b, j in nn:
        indeg[j] += 1
    mutual = sum(1 for i, (a, b, j) in enumerate(nn) if nn[j][2] == i) / n
    return dict(
        d1_mean=statistics.fmean(d1), d1_med=statistics.median(d1),
        mutual=mutual, ratio_med=statistics.median(ratio),
        ratio_mean=statistics.fmean(ratio),
        p_r2=sum(r > 2 for r in ratio)/n, p_r3=sum(r > 3 for r in ratio)/n,
        indeg0=sum(k == 0 for k in indeg)/n,
        indeg_ge3=sum(k >= 3 for k in indeg)/n,
        indeg_max=max(indeg), indeg_mean=statistics.fmean(indeg),
        ratio_max=max(ratio))

def run_poisson(n=2000, reps=120, seed=143001):
    rng = random.Random(seed)
    agg = []
    pooled_ratio = []
    for _ in range(reps):
        pts = [(rng.random(), rng.random()) for _ in range(n)]
        nn = nn_grid(pts)
        agg.append(summarize(nn, n, math.sqrt(n)))
        pooled_ratio += [b/a for a, b, j in nn]
    return agg, pooled_ratio

def run_jitter(side=45, reps=60, seed=143002, jitter=0.3):
    rng = random.Random(seed)
    n = side*side
    agg = []
    for _ in range(reps):
        pts = [(((i+0.5)+(rng.random()*2-1)*jitter)/side % 1.0,
                ((j+0.5)+(rng.random()*2-1)*jitter)/side % 1.0)
               for i in range(side) for j in range(side)]
        agg.append(summarize(nn_grid(pts), n, math.sqrt(n)))
    return agg

def run_1d(n=2000, reps=200, seed=143003):
    rng = random.Random(seed)
    agg = []
    for _ in range(reps):
        xs = sorted(rng.random() for _ in range(n))
        nn_idx, d1 = [], []
        for i in range(n):
            left = xs[i] - xs[i-1] if i > 0 else xs[i] + 1 - xs[-1]
            right = xs[i+1] - xs[i] if i < n-1 else xs[0] + 1 - xs[i]
            if left < right:
                nn_idx.append((i-1) % n); d1.append(n*left)
            else:
                nn_idx.append((i+1) % n); d1.append(n*right)
        mutual = sum(1 for i in range(n) if nn_idx[nn_idx[i]] == i)/n
        agg.append(dict(d1_mean=statistics.fmean(d1),
                        d1_med=statistics.median(d1), mutual=mutual))
    return agg

def report(name, agg):
    keys = agg[0].keys()
    parts = []
    for k in keys:
        vals = [a[k] for a in agg]
        m = statistics.fmean(vals)
        se = statistics.pstdev(vals)/math.sqrt(len(vals)) if len(vals) > 1 else 0
        parts.append(f"{k}={m:.4f}(se{se:.4f})")
    print(name, " ".join(parts), flush=True)
    return {k: statistics.fmean([a[k] for a in agg]) for k in keys}

if __name__ == "__main__":
    t0 = time.time()
    smoke = "--smoke" in sys.argv
    reps = 5 if smoke else 120
    agg, pooled = run_poisson(reps=reps)
    report(f"poisson N=2000 reps={reps}", agg)
    print(f"pooled ratio mean={statistics.fmean(pooled):.4f} "
          f"med={statistics.median(pooled):.4f} max={max(pooled):.2f} "
          f"n={len(pooled)}", flush=True)
    if not smoke:
        agg2, pooled2 = run_poisson(reps=60, seed=999143)
        report("poisson altseed reps=60", agg2)
        print(f"alt pooled ratio mean={statistics.fmean(pooled2):.4f} "
              f"med={statistics.median(pooled2):.4f}", flush=True)
        report("jittered lattice 45x45 reps=60", run_jitter())
        report("1d circle N=2000 reps=200", run_1d())
    print(f"elapsed={time.time()-t0:.1f}s")
