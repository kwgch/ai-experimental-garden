"""exp428 (追試, Uncertainty427): NM崩壊は再起動・compass・座標降下で救えるか。

sphere/ellipsoid(cond1e6)/Rosenbrock d=20,40、reps4、maxev60000。
手法: NM適応(Gao-Han) / NM再起動(seg10000) / compass pattern search /
座標降下(座標ごとのstep適応)。頑健性: 回転ellipsoid d20。
代替機構: 再起動で全て救える、または座標降下が常時最良。
中心チェック: evは中央値と平均、fは中央値(失敗時は裾が重い)。
"""
import math
import os
import random
import statistics

SCALE = float(os.environ.get("SCALE", "1"))
REPS = max(2, int(4 * SCALE)) if SCALE < 1 else 4
MAXEV = max(4000, int(60000 * SCALE))


def nelder_mead(f, x0, step=0.5, maxev=60000, tol=1e-10):
    d = len(x0)
    a, g, r, s = 1.0, 1 + 2 / d, 0.75 - 1 / (2 * d), 1 - 1 / d
    pts = [list(x0)]
    for i in range(d):
        p = list(x0)
        p[i] += step
        pts.append(p)
    vals = [f(p) for p in pts]
    ev = d + 1
    total = [sum(p[i] for p in pts) for i in range(d)]
    while ev < maxev:
        order = sorted(range(d + 1), key=lambda i: vals[i])
        pts = [pts[i] for i in order]
        vals = [vals[i] for i in order]
        if vals[0] < tol:
            break
        if max(math.dist(pts[0], p) for p in pts[1:]) < 1e-12:
            break
        cent = [(total[i] - pts[-1][i]) / d for i in range(d)]
        xr = [cent[i] + a * (cent[i] - pts[-1][i]) for i in range(d)]
        fr = f(xr)
        ev += 1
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
    k = min(range(d + 1), key=lambda i: vals[i])
    return dict(f=vals[k], ev=ev, xbest=pts[k])


def nm_restart(f, x0, maxev, tol, seg=10000):
    ev, x, step, restarts, best = 0, list(x0), 0.5, 0, 1e300
    seg = max(1000, int(seg * SCALE)) if SCALE < 1 else seg
    while ev < maxev:
        r = nelder_mead(f, x, step=step, maxev=min(seg, maxev - ev), tol=tol)
        ev += r["ev"]
        x, best = r["xbest"], r["f"]
        if best < tol:
            break
        restarts += 1
        step = min(0.5, max(1e-3, 0.05 * math.sqrt(best)))
    return dict(f=best, ev=ev, restarts=restarts)


def compass(f, x0, maxev, tol):
    x = list(x0)
    fx = f(x)
    ev, step, d = 1, 0.5, len(x)
    while ev < maxev and fx >= tol and step > 1e-9:
        improved = False
        for i in range(d):
            for sgn in (1, -1):
                if ev >= maxev:
                    break
                x[i] += sgn * step
                fy = f(x)
                ev += 1
                if fy < fx:
                    fx, improved = fy, True
                    break
                x[i] -= sgn * step
            if improved:
                break
        if not improved:
            step *= 0.5
    return dict(f=fx, ev=ev)


def coord(f, x0, maxev, tol):
    x = list(x0)
    fx = f(x)
    ev, d = 1, len(x)
    steps = [0.5] * d
    while ev < maxev and fx >= tol and max(steps) > 1e-9:
        for i in range(d):
            improved = True
            while improved and ev < maxev:
                improved = False
                for sgn in (1, -1):
                    x[i] += sgn * steps[i]
                    fy = f(x)
                    ev += 1
                    if fy < fx:
                        fx, improved = fy, True
                        break
                    x[i] -= sgn * steps[i]
            steps[i] *= 0.5
    return dict(f=fx, ev=ev)


def sphere(x):
    return sum(v * v for v in x)


def ellipsoid(x):
    d = len(x)
    return sum((10 ** (6 * i / max(d - 1, 1))) * v * v
               for i, v in enumerate(x))


def rosen(x):
    return sum(100 * (x[i + 1] - x[i] ** 2) ** 2 + (1 - x[i]) ** 2
               for i in range(len(x) - 1))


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


METHODS = [
    ("nm_ad", lambda f, x, tol: nelder_mead(f, x, maxev=MAXEV, tol=tol)),
    ("nm_re", lambda f, x, tol: nm_restart(f, x, MAXEV, tol)),
    ("compass", lambda f, x, tol: compass(f, x, MAXEV, tol)),
    ("coord", lambda f, x, tol: coord(f, x, MAXEV, tol)),
]


def run(label, f, d, tol, box):
    for name, method in METHODS:
        rng = random.Random(1000 + d)
        rows = []
        for _ in range(REPS):
            x0 = [rng.uniform(-box, box) for _ in range(d)]
            rows.append(method(f, x0, tol))
        evs = [r["ev"] for r in rows]
        fs = [r["f"] for r in rows]
        succ = sum(1 for v in fs if v < tol) / REPS
        print(f"{label} d={d} {name} reps={REPS} succ={succ:.2f} "
              f"ev_med={statistics.median(evs):.0f} "
              f"ev_mean={statistics.mean(evs):.0f} "
              f"ev_sd={statistics.pstdev(evs):.0f} "
              f"f_med={statistics.median(fs):.3e}", flush=True)


def main():
    for label, f, tol, box in (("sphere", sphere, 1e-10, 2.0),
                               ("ellip", ellipsoid, 1e-8, 2.0),
                               ("rosen", rosen, 1e-8, 1.5)):
        for d in (20, 40):
            run(label, f, d, tol, box)
    run("rotellip", rotated_ellipsoid(20, 77), 20, 1e-8, 2.0)


if __name__ == "__main__":
    main()
