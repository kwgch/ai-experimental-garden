"""exp320: damped Newton lambda sweep (Uncertainty319).

z^3-1 (and z^4-1 robustness), disk R=1.5 random points.
alpha from perturbation disagreement f(eps) ~ eps^alpha.
"""
import cmath, math, random, statistics, sys

SCALE = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 320

def newton(z, lam, deg, cap=500):
    for it in range(1, cap+1):
        f = z**deg - 1
        if abs(f) < 1e-10:
            return z, it-1, True
        z = z - lam * f / (deg * z**(deg-1)) if z != 0 else z + 0.1
        if abs(z) > 1e6:
            return z, it, False
    return z, cap, abs(z**deg - 1) < 1e-10

def root_index(z, deg):
    roots = [cmath.exp(2j*math.pi*k/deg) for k in range(deg)]
    return min(range(deg), key=lambda k: abs(z - roots[k]))

def run(deg, lam, pts, rng, pert_n):
    labels, iters, unconv = [], [], 0
    for z in pts:
        w, it, ok = newton(z, lam, deg)
        labels.append(root_index(w, deg) if ok else -1)
        iters.append(it)
        if not ok: unconv += 1
    frac = [labels.count(k)/len(pts) for k in range(deg)]
    # perturbation disagreement
    base = pts[:pert_n]
    eps_list = [1e-2, 1e-3, 1e-4, 1e-5]
    fr = []
    for eps in eps_list:
        dis = 0
        for i, z in enumerate(base):
            ang = rng.uniform(0, 2*math.pi)
            z2 = z + eps*cmath.exp(1j*ang)
            w2, _, ok2 = newton(z2, lam, deg)
            lab2 = root_index(w2, deg) if ok2 else -1
            if lab2 != labels[i]: dis += 1
        fr.append(dis/len(base))
    # log-log slope (least squares)
    xs = [math.log(e) for e in eps_list]; ys = [math.log(max(f, 0.5/len(base))) for f in fr]
    mx, my = statistics.mean(xs), statistics.mean(ys)
    alpha = sum((x-mx)*(y-my) for x, y in zip(xs, ys)) / sum((x-mx)**2 for x in xs)
    it_sorted = sorted(iters)
    print(f"deg={deg} lambda={lam} frac={[round(f,4) for f in frac]} unconv={unconv/len(pts):.4f} "
          f"iter_median={statistics.median(iters)} iter_mean={statistics.mean(iters):.2f} "
          f"iter_q99={it_sorted[int(0.99*len(iters))]} alpha={alpha:.4f} "
          f"f_eps={[round(f,5) for f in fr]}")

def main():
    rng = random.Random(SEED)
    npts = max(500, int(30000*SCALE))
    pert_n = max(300, int(8000*SCALE))
    pts = []
    for _ in range(npts):
        r = 1.5*math.sqrt(rng.random()); a = rng.uniform(0, 2*math.pi)
        pts.append(r*cmath.exp(1j*a))
    for lam in [0.3, 0.5, 0.7, 0.85, 1.0]:
        run(3, lam, pts, rng, pert_n)
    run(4, 0.5, pts, rng, pert_n)
    run(4, 1.0, pts, rng, pert_n)

if __name__ == "__main__":
    main()
