"""Exp148 (Uncertainty149): does NN selection universality break under
anisotropy or clustering? Aspect-ratio torus (area 1) interpolates 2D->1D;
Thomas cluster process tests local-Poisson vs global-homogeneity."""
import importlib.util, math, random, statistics, sys, time
spec = importlib.util.spec_from_file_location(
    "exp143", "/home/hatch/workspace/experimental-garden/experiments/"
              "exp143_poisson_nearest_neighbor.py")
m143 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m143)

def nn_rect(pts, lx, ly):
    """NN on rectangle torus lx x ly via grid buckets."""
    n = len(pts)
    cell = 2.0 / math.sqrt(n)  # ~2 mean spacings (area=1)
    nx = max(1, int(lx / cell)); ny = max(1, int(ly / cell))
    buckets = {}
    for j, (x, y) in enumerate(pts):
        buckets.setdefault((int(x / lx * nx) % nx, int(y / ly * ny) % ny), []).append(j)
    def d2(a, b):
        dx = abs(a[0] - b[0]); dx = min(dx, lx - dx)
        dy = abs(a[1] - b[1]); dy = min(dy, ly - dy)
        return dx * dx + dy * dy
    out = []
    cw = min(lx / nx, ly / ny)
    for i, p in enumerate(pts):
        cx, cy = int(p[0] / lx * nx) % nx, int(p[1] / ly * ny) % ny
        cand, ring = [], 0
        while True:
            for gx in range(cx - ring, cx + ring + 1):
                for gy in range(cy - ring, cy + ring + 1):
                    if max(abs(gx - cx), abs(gy - cy)) != ring:
                        continue
                    for j in buckets.get((gx % nx, gy % ny), ()):
                        if j != i:
                            cand.append((d2(p, pts[j]), j))
            if len(cand) >= 2:
                cand.sort()
                if cand[1][0] < (ring * cw) ** 2:
                    break
            ring += 1
            if ring > max(nx, ny):
                cand.sort(); break
        seen, uniq = set(), []
        for dd, j in cand:
            if j not in seen:
                seen.add(j); uniq.append((dd, j))
        out.append((math.sqrt(uniq[0][0]), math.sqrt(uniq[1][0]), uniq[0][1]))
    return out

def agg_report(label, aggs):
    keys = ["mutual", "indeg0", "indeg_ge3", "d1_mean", "ratio_med"]
    parts = []
    for k in keys:
        v = [a[k] for a in aggs]
        se = statistics.pstdev(v) / math.sqrt(len(v))
        parts.append(f"{k}={statistics.fmean(v):.4f}(SE{se:.4f})")
    print(label, " ".join(parts), flush=True)

def run_aspect(aspect, n=2000, reps=40, seed=148001):
    rng = random.Random(seed + int(aspect * 10))
    lx, ly = math.sqrt(aspect), 1 / math.sqrt(aspect)
    aggs = []
    for _ in range(reps):
        pts = [(rng.random() * lx, rng.random() * ly) for _ in range(n)]
        aggs.append(m143.summarize(nn_rect(pts, lx, ly), n, math.sqrt(n)))
    return aggs

def run_cluster(sigma, parents=100, children=20, reps=40, seed=148101):
    rng = random.Random(seed + int(sigma * 100000))
    aggs = []
    for _ in range(reps):
        pts = []
        for _ in range(parents):
            px, py = rng.random(), rng.random()
            for _ in range(children):
                pts.append(((px + rng.gauss(0, sigma)) % 1.0,
                            (py + rng.gauss(0, sigma)) % 1.0))
        aggs.append(m143.summarize(m143.nn_grid(pts), len(pts), math.sqrt(len(pts))))
    return aggs

if __name__ == "__main__":
    t0 = time.time(); smoke = "--smoke" in sys.argv
    reps = 3 if smoke else 40
    for a in [1, 4, 16, 64]:
        agg_report(f"aspect={a} reps={reps}", run_aspect(a, reps=reps))
    for s in [0.01, 0.003, 0.03]:
        agg_report(f"cluster sigma={s} reps={reps}", run_cluster(s, reps=reps))
    if not smoke:
        agg_report("aspect=16 altseed", run_aspect(16, reps=reps, seed=999148))
        agg_report("cluster sigma=0.01 altseed", run_cluster(0.01, reps=reps, seed=999148))
    print(f"elapsed={time.time()-t0:.1f}s")
