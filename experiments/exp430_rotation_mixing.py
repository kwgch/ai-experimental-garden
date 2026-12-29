"""exp430 (追試, Uncertainty430): 座標降下崩壊は回転角でなく重み比の混合で
決まるか。隣接ペア/連鎖/極端ペア回転、Powell、NM対照。

ellipsoid cond1e6、d20/40、reps4、maxev60000、tol1e-8。
代替機構: 回転角が大きいほど単調に崩れる。
中心チェック: ev中央値/平均/sd、f中央値 (失敗時は裾が重い) を分離。
"""
import math
import os
import random
import statistics

SCALE = float(os.environ.get("SCALE", "1"))
REPS = 4 if SCALE >= 1 else 2
MAXEV = 60000 if SCALE >= 1 else 20000
TOL = 1e-8


def nelder_mead(f, x0, step=0.5, maxev=MAXEV, tol=TOL):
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
    return dict(f=vals[k], ev=ev)


def compass(f, x0, maxev=MAXEV, tol=TOL):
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


def coord(f, x0, maxev=MAXEV, tol=TOL):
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


def powell(f, x0, maxev=MAXEV, tol=TOL):
    """古典Powell: golden直線探索 + 方向置換 (従属化対策なし)。"""
    d = len(x0)
    x = list(x0)
    fx = f(x)
    ev = [1]
    dirs = [[1.0 if i == j else 0.0 for j in range(d)] for i in range(d)]

    def line(x, fx, p):
        lo, hi = -2.0, 2.0
        gr = (math.sqrt(5) - 1) / 2
        c = hi - gr * (hi - lo)
        dd = lo + gr * (hi - lo)
        fc = f([x[i] + c * p[i] for i in range(d)])
        fd = f([x[i] + dd * p[i] for i in range(d)])
        ev[0] += 2
        for _ in range(50):
            if fc < fd:
                hi, dd, fd = dd, c, fc
                c = hi - gr * (hi - lo)
                fc = f([x[i] + c * p[i] for i in range(d)])
            else:
                lo, c, fc = c, dd, fd
                dd = lo + gr * (hi - lo)
                fd = f([x[i] + dd * p[i] for i in range(d)])
            ev[0] += 1
            if ev[0] >= maxev:
                break
        t = (lo + hi) / 2
        y = [x[i] + t * p[i] for i in range(d)]
        fy = f(y)
        ev[0] += 1
        return (y, fy) if fy < fx else (x, fx)

    while ev[0] < maxev and fx >= tol:
        x_start, f_start = list(x), fx
        for i in range(d):
            x, fx = line(x, fx, dirs[i])
            if fx < tol or ev[0] >= maxev:
                break
        if fx < tol or ev[0] >= maxev:
            break
        p = [x[i] - x_start[i] for i in range(d)]
        nrm = math.sqrt(sum(t * t for t in p))
        if nrm < 1e-12:
            break
        p = [t / nrm for t in p]
        x, fx = line(x, fx, p)
        dirs = dirs[1:] + [p]
        if f_start - fx < 1e-14 * max(1.0, f_start):
            # 停滞しても予算まで回す (従属化の観測)
            pass
    return dict(f=fx, ev=ev[0])


def make_rotated(d, theta, mode):
    w = [10 ** (6 * i / max(d - 1, 1)) for i in range(d)]
    c, s = math.cos(theta), math.sin(theta)

    def f(x):
        y = list(x)
        if mode == "pairs":
            for i in range(0, d - 1, 2):
                y[i] = c * x[i] - s * x[i + 1]
                y[i + 1] = s * x[i] + c * x[i + 1]
        elif mode == "chain":
            for i in range(d - 1):
                a, b = y[i], y[i + 1]
                y[i] = c * a - s * b
                y[i + 1] = s * a + c * b
        elif mode == "extreme":
            y[0] = c * x[0] - s * x[-1]
            y[-1] = s * x[0] + c * x[-1]
        elif mode == "none":
            pass
        return sum(w[i] * y[i] * y[i] for i in range(d))

    return f


METHODS = {"coord": coord, "compass": compass,
           "powell": powell, "nm_ad": nelder_mead}


def run(mode, theta, d, methods):
    f = make_rotated(d, theta, mode)
    for name in methods:
        rng = random.Random(1000 + d)
        rows = []
        for _ in range(REPS):
            x0 = [rng.uniform(-2, 2) for _ in range(d)]
            rows.append(METHODS[name](f, x0))
        evs = [r["ev"] for r in rows]
        fs = [r["f"] for r in rows]
        succ = sum(1 for v in fs if v < TOL) / REPS
        print(f"{mode} theta={theta} d={d} {name} reps={REPS} "
              f"succ={succ:.2f} ev_med={statistics.median(evs):.0f} "
              f"ev_mean={statistics.mean(evs):.0f} "
              f"ev_sd={statistics.pstdev(evs):.0f} "
              f"f_med={statistics.median(fs):.3e}", flush=True)


def main():
    run("none", 0.0, 20, ["coord"])
    run("pairs", math.pi / 4, 20, ["coord"])
    run("none", 0.0, 40, ["coord"])
    run("pairs", math.pi / 4, 40, ["coord"])
    for theta in (0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.785):
        run("chain", theta, 20, ["coord"])
    run("chain", 0.4, 20, ["compass"])
    run("chain", 0.6, 20, ["compass", "powell", "nm_ad"])
    run("chain", 0.785, 20, ["powell", "nm_ad"])
    for theta in (0.001, 0.003, 0.01, 0.1, math.pi / 4):
        run("extreme", theta, 20, ["coord"])
    run("chain", 0.3, 40, ["coord"])


if __name__ == "__main__":
    main()
