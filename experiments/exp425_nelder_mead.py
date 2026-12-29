"""exp425: Nelder-Mead の次元崩壊は shrink ではなく単体体積の指数的潰れか。

sphere/ellipsoid(cond1e6)/Rosenbrock/Rastrigin, d=2..40, 標準係数対
Gao-Han適応係数。評価回数・成功率・shrink率・正規化単体体積
log10(V/diam^d) を測る。代替機構: 失敗は単に評価予算が d に比例して
足りないだけで、適応係数でも救えない。頑健性: 回転ellipsoid、ノイズ付きsphere。
"""
import math
import os
import random
import statistics

SCALE = float(os.environ.get("SCALE", "1"))
REPS = max(2, int(8 * SCALE))
MAXEV = max(2000, int(40000 * SCALE))


def nelder_mead(f, x0, step=0.5, adaptive=False, maxev=40000, tol=1e-10):
    d = len(x0)
    if adaptive:
        a, g, r, s = 1.0, 1 + 2 / d, 0.75 - 1 / (2 * d), 1 - 1 / d
    else:
        a, g, r, s = 1.0, 2.0, 0.5, 0.5
    pts = [list(x0)]
    for i in range(d):
        p = list(x0)
        p[i] += step
        pts.append(p)
    vals = [f(p) for p in pts]
    ev = d + 1
    total = [sum(p[i] for p in pts) for i in range(d)]
    shrinks = steps = 0
    while ev < maxev:
        order = sorted(range(d + 1), key=lambda i: vals[i])
        pts = [pts[i] for i in order]
        vals = [vals[i] for i in order]
        if vals[0] < tol:
            break
        diam = max(math.dist(pts[0], p) for p in pts[1:])
        if diam < 1e-12:
            break
        cent = [(total[i] - pts[-1][i]) / d for i in range(d)]
        xr = [cent[i] + a * (cent[i] - pts[-1][i]) for i in range(d)]
        fr = f(xr)
        ev += 1
        steps += 1
        newp = newv = None
        if fr < vals[0]:
            xe = [cent[i] + g * (xr[i] - cent[i]) for i in range(d)]
            fe = f(xe)
            ev += 1
            newp, newv = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            newp, newv = xr, fr
        else:
            if fr < vals[-1]:
                xc = [cent[i] + r * (xr[i] - cent[i]) for i in range(d)]
            else:
                xc = [cent[i] + r * (pts[-1][i] - cent[i]) for i in range(d)]
            fc = f(xc)
            ev += 1
            if fc < min(fr, vals[-1]):
                newp, newv = xc, fc
            else:
                shrinks += 1
                for i in range(1, d + 1):
                    pts[i] = [pts[0][j] + s * (pts[i][j] - pts[0][j])
                              for j in range(d)]
                    vals[i] = f(pts[i])
                    ev += 1
                total = [sum(p[i] for p in pts) for i in range(d)]
        if newp is not None:
            for i in range(d):
                total[i] += newp[i] - pts[-1][i]
            pts[-1], vals[-1] = newp, newv
    order = sorted(range(d + 1), key=lambda i: vals[i])
    pts = [pts[i] for i in order]
    vals = [vals[i] for i in order]
    return dict(f=vals[0], ev=ev, shrinkfrac=shrinks / max(steps, 1),
                logvol=logvol_norm(pts), xbest=pts[0])


def logvol_norm(pts):
    """log10(単体体積 / 直径^d)。潰れた単体ほど負に大きい。"""
    d = len(pts) - 1
    edges = [[pts[i + 1][j] - pts[0][j] for j in range(d)] for i in range(d)]
    G = [[sum(edges[i][k] * edges[j][k] for k in range(d))
          for j in range(d)] for i in range(d)]
    L = [[0.0] * d for _ in range(d)]
    logdet = 0.0
    for i in range(d):
        for j in range(i + 1):
            v = G[i][j] - sum(L[i][k] * L[j][k] for k in range(j))
            if i == j:
                if v <= 0:
                    return -99.0
                L[i][j] = math.sqrt(v)
                logdet += 2 * math.log(L[i][j])
            else:
                L[i][j] = v / L[j][j]
    diam = max(math.dist(pts[0], p) for p in pts[1:])
    if diam <= 0:
        return -99.0
    return (0.5 * logdet - math.lgamma(d + 1)) / math.log(10) \
        - d * math.log10(diam)


def sphere(x):
    return sum(v * v for v in x)


def ellipsoid(x):
    d = len(x)
    return sum((10 ** (6 * i / max(d - 1, 1))) * v * v
               for i, v in enumerate(x))


def rosen(x):
    return sum(100 * (x[i + 1] - x[i] ** 2) ** 2 + (1 - x[i]) ** 2
               for i in range(len(x) - 1))


def rastrigin(x):
    return 10 * len(x) + sum(v * v - 10 * math.cos(2 * math.pi * v)
                              for v in x)


def rotated_ellipsoid(d, seed):
    rng = random.Random(seed)
    rows = []
    for _ in range(d):
        v = [rng.gauss(0, 1) for _ in range(d)]
        for q in rows:
            dot = sum(v[i] * q[i] for i in range(d))
            v = [v[i] - dot * q[i] for i in range(d)]
        nrm = math.sqrt(sum(t * t for t in v))
        rows.append([t / nrm for t in v])
    w = [10 ** (6 * i / max(d - 1, 1)) for i in range(d)]

    def f(x):
        return sum(w[i] * (sum(rows[i][j] * x[j] for j in range(d))) ** 2
                   for i in range(d))
    return f


def run(label, f, d, tol, adaptive, reps=REPS, maxev=MAXEV, box=2.0,
        true_f=None):
    rng = random.Random(1000 + d)
    rows = []
    for _ in range(reps):
        x0 = [rng.uniform(-box, box) for _ in range(d)]
        rows.append(nelder_mead(f, x0, adaptive=adaptive, maxev=maxev,
                                tol=tol))
    succ = sum(1 for r in rows if r["f"] < tol) / reps
    evs = [r["ev"] for r in rows]
    fs = [(true_f(r["xbest"]) if true_f else r["f"]) for r in rows]
    print(f"{label} d={d} {'ad' if adaptive else 'std'} reps={reps} "
          f"succ={succ:.2f} ev_med={statistics.median(evs):.0f} "
          f"ev_mean={statistics.mean(evs):.0f} "
          f"ev_sd={statistics.pstdev(evs):.0f} "
          f"shrinkfrac={statistics.mean(r['shrinkfrac'] for r in rows):.3f} "
          f"logvol={statistics.mean(r['logvol'] for r in rows):.2f} "
          f"f_med={statistics.median(fs):.3e}", flush=True)
    return rows


def main():
    for label, f, tol in (("sphere", sphere, 1e-10),
                          ("ellip", ellipsoid, 1e-8),
                          ("rosen", rosen, 1e-8)):
        for d in (2, 5, 10, 20, 40):
            for ad in (False, True):
                run(label, f, d, tol, ad, box=1.5 if label == "rosen" else 2.0)
    for d in (5, 10, 20):
        for ad in (False, True):
            run("rast", rastrigin, d, 1e-6, ad)
    # 頑健性1: 回転ellipsoid (軸整列でない悪条件)
    for d in (10, 20):
        for ad in (False, True):
            run("rotellip", rotated_ellipsoid(d, 77), d, 1e-8, ad)
    # 頑健性2: ノイズ付きsphere (sigma=1e-8, 真値で評価)
    for ad in (False, True):
        nrng = random.Random(555)
        run("noisysphere", lambda x: sphere(x) + nrng.gauss(0, 1e-8),
            10, 1e-10, ad, maxev=max(1000, int(20000 * SCALE)),
            true_f=sphere)


if __name__ == "__main__":
    main()
