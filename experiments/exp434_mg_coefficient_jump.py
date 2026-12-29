"""exp434 (追試, Uncertainty433): MG係数跳びは界面の粗格子整列で
再離散化が発散し、Galerkinでもcheckerは遅いか。異方性semicoarseningと3D。

2D -div(a grad u), aは節点値、面係数は調和平均、n=63, V(2,2) weighted
Jacobi w=0.8。粗格子: sample/harmonic再離散化 (残差x4スケール) 対
Galerkin A_c=R A P (R=full weighting, P=双線形)。
代替機構: kappaが大きければ整列によらず発散 / Galerkinなら常に速い /
異方性回復には線平滑化が必須。
中心チェック: 因子は中央値、発散時は相対残差そのものを併記 (平均は
発散で壊れる)。決定的計算でノイズなし、効果は桁の分離。
"""
import math
import os
import random

SCALE = float(os.environ.get("SCALE", "1"))
TOL = 1e-6


def fine_stencil(nx, ny, afunc, eps=1.0, yscale=1.0):
    a = [[afunc(i, j) for j in range(ny)] for i in range(nx)]
    st = []
    for i in range(nx):
        row = []
        for j in range(ny):
            d = {}
            diag = 0.0
            for di, dj, scale in ((1, 0, eps), (-1, 0, eps),
                                  (0, 1, yscale), (0, -1, yscale)):
                ni, nj = i + di, j + dj
                if 0 <= ni < nx and 0 <= nj < ny:
                    af = 2 * a[i][j] * a[ni][nj] / (a[i][j] + a[ni][nj])
                    d[(di, dj)] = -scale * af
                    diag += scale * af
                else:
                    diag += scale * a[i][j]
            d[(0, 0)] = diag
            row.append(d)
        st.append(row)
    return (nx, ny, st)


def apply_op(level, u):
    nx, ny, st = level
    return [[sum(c * (u[i + di][j + dj]
                       if 0 <= i + di < nx and 0 <= j + dj < ny else 0.0)
                 for (di, dj), c in st[i][j].items())
             for j in range(ny)] for i in range(nx)]


def smooth(level, u, f, sweeps, w=0.8):
    nx, ny, st = level
    for _ in range(sweeps):
        au = apply_op(level, u)
        u = [[u[i][j] + w / st[i][j][(0, 0)] * (f[i][j] - au[i][j])
              for j in range(ny)] for i in range(nx)]
    return u


def norm(u):
    return math.sqrt(sum(v * v for row in u for v in row))


def restrict_fw(r):
    nx, ny = len(r), len(r[0])
    mx, my = (nx - 1) // 2, (ny - 1) // 2
    out = [[0.0] * my for _ in range(mx)]
    for i in range(mx):
        for j in range(my):
            ci, cj = 2 * i + 1, 2 * j + 1
            s = 4 * r[ci][cj]
            s += 2 * (r[ci - 1][cj] + r[ci + 1][cj] +
                      r[ci][cj - 1] + r[ci][cj + 1])
            s += (r[ci - 1][cj - 1] + r[ci - 1][cj + 1] +
                  r[ci + 1][cj - 1] + r[ci + 1][cj + 1])
            out[i][j] = s / 16.0
    return out


def prolong_add(u, e):
    for i in range(len(e)):
        for j in range(len(e[0])):
            ci, cj = 2 * i + 1, 2 * j + 1
            v = e[i][j]
            for di, dj, w in ((0, 0, 1), (-1, 0, .5), (1, 0, .5),
                              (0, -1, .5), (0, 1, .5), (-1, -1, .25),
                              (-1, 1, .25), (1, -1, .25), (1, 1, .25)):
                u[ci + di][cj + dj] += w * v
    return u


def galerkin(level):
    """A_c = R A P as 9-point stencils, via sparse basis impulses."""
    nx, ny, st = level
    mx, my = (nx - 1) // 2, (ny - 1) // 2
    cols = [[dict() for _ in range(my)] for _ in range(mx)]
    for ci in range(mx):
        for cj in range(my):
            fine = {}
            for di, dj, w in ((0, 0, 1), (-1, 0, .5), (1, 0, .5),
                              (0, -1, .5), (0, 1, .5), (-1, -1, .25),
                              (-1, 1, .25), (1, -1, .25), (1, 1, .25)):
                fine[(2 * ci + 1 + di, 2 * cj + 1 + dj)] = w
            af = {}
            for (qi, qj), v in fine.items():
                for di in (-1, 0, 1):
                    for dj in (-1, 0, 1):
                        pi, pj = qi - di, qj - dj
                        if 0 <= pi < nx and 0 <= pj < ny:
                            c = st[pi][pj].get((di, dj))
                            if c:
                                af[(pi, pj)] = af.get((pi, pj), 0) + c * v
            for (i, j), v in af.items():
                for a_ in range(max(0, (i - 2) // 2), min(mx, (i + 1) // 2 + 1)):
                    di = i - (2 * a_ + 1)
                    if abs(di) > 1:
                        continue
                    for b_ in range(max(0, (j - 2) // 2),
                                    min(my, (j + 1) // 2 + 1)):
                        dj = j - (2 * b_ + 1)
                        if abs(dj) > 1:
                            continue
                        w = (2 - abs(di)) * (2 - abs(dj)) / 16.0
                        key = (a_ - ci, b_ - cj)
                        cols[ci][cj][key] = cols[ci][cj].get(key, 0) + w * v
    rows = [[dict() for _ in range(my)] for _ in range(mx)]
    for ci in range(mx):
        for cj in range(my):
            for (da, db), v in cols[ci][cj].items():
                a_, b_ = ci + da, cj + db
                if 0 <= a_ < mx and 0 <= b_ < my:
                    rows[a_][b_][(ci - a_, cj - b_)] = v
    return (mx, my, rows)


def build_levels(n, afunc, mode, eps=1.0):
    levels = [fine_stencil(n, n, afunc, eps)]
    while levels[-1][0] > 3:
        m = (levels[-1][0] - 1) // 2
        lev = len(levels)
        if mode == "galerkin":
            levels.append(galerkin(levels[-1]))
        elif mode == "sample":
            step = 2 ** lev
            levels.append(fine_stencil(
                m, m, lambda i, j, s=step: afunc((i + 1) * s - 1,
                                                 (j + 1) * s - 1), eps))
        elif mode == "harmonic":
            step = 2 ** lev

            def af(i, j, s=step):
                vals = [afunc(x, y) for x in range(i * s, (i + 1) * s)
                        for y in range(j * s, (j + 1) * s)]
                return len(vals) / sum(1.0 / v for v in vals)
            levels.append(fine_stencil(m, m, af, eps))
        else:
            raise ValueError(mode)
    return levels


def vcycle(levels, idx, u, f, scale):
    level = levels[idx]
    nx, ny = level[0], level[1]
    if idx == len(levels) - 1:
        return smooth(level, u, f, 80)
    u = smooth(level, u, f, 2)
    au = apply_op(level, u)
    r = [[f[i][j] - au[i][j] for j in range(ny)] for i in range(nx)]
    rc = [[scale * v for v in row] for row in restrict_fw(r)]
    ec = [[0.0] * levels[idx + 1][1] for _ in range(levels[idx + 1][0])]
    ec = vcycle(levels, idx + 1, ec, rc, scale)
    u = prolong_add(u, ec)
    return smooth(level, u, f, 2)


def mg_run(n, afunc, mode, eps=1.0, seed=1, max_cycles=40):
    levels = build_levels(n, afunc, mode, eps)
    rng = random.Random(seed)
    u = [[rng.uniform(-1, 1) for _ in range(n)] for _ in range(n)]
    f = [[0.0] * n for _ in range(n)]
    n0 = norm(u)
    prev = 1.0
    facs = []
    scale = 1.0 if mode == "galerkin" else 4.0
    for c in range(1, max_cycles + 1):
        u = vcycle(levels, 0, u, f, scale)
        rel = norm(u) / n0
        facs.append(rel / prev)
        prev = rel
        if rel < TOL or rel > 1e12:
            break
    return c, sorted(facs)[len(facs) // 2], prev


# ---- semicoarsening: coarsen only y (strong direction when eps<<1) ----
def semi_levels(n, eps):
    levels = []
    ny = n
    lev = 0
    while True:
        # operator normalized by h_x^2: y term scales as (h_x/h_y)^2
        levels.append(fine_stencil(n, ny, lambda i, j: 1.0, eps,
                                   yscale=4.0 ** (-lev)))
        lev += 1
        if ny <= 3:
            break
        ny = (ny - 1) // 2
    return levels


def restrict_y(r):
    nx, ny = len(r), len(r[0])
    my = (ny - 1) // 2
    return [[(r[i][2 * j] + 2 * r[i][2 * j + 1] + r[i][2 * j + 2]) / 4.0
             for j in range(my)] for i in range(nx)]


def prolong_y_add(u, e):
    for i in range(len(e)):
        for j in range(len(e[0])):
            cj = 2 * j + 1
            u[i][cj] += e[i][j]
            u[i][cj - 1] += e[i][j] / 2
            u[i][cj + 1] += e[i][j] / 2
    return u


def semi_vcycle(levels, idx, u, f):
    level = levels[idx]
    nx, ny = level[0], level[1]
    if idx == len(levels) - 1:
        return smooth(level, u, f, 200)
    u = smooth(level, u, f, 2)
    au = apply_op(level, u)
    r = [[f[i][j] - au[i][j] for j in range(ny)] for i in range(nx)]
    rc = restrict_y(r)
    ec = [[0.0] * levels[idx + 1][1] for _ in range(nx)]
    ec = semi_vcycle(levels, idx + 1, ec, rc)
    u = prolong_y_add(u, ec)
    return smooth(level, u, f, 2)


def semi_run(n, eps, seed=1, max_cycles=40):
    levels = semi_levels(n, eps)
    rng = random.Random(seed)
    u = [[rng.uniform(-1, 1) for _ in range(n)] for _ in range(n)]
    f = [[0.0] * n for _ in range(n)]
    n0 = norm(u)
    prev = 1.0
    facs = []
    for c in range(1, max_cycles + 1):
        u = semi_vcycle(levels, 0, u, f)
        rel = norm(u) / n0
        facs.append(rel / prev)
        prev = rel
        if rel < TOL or rel > 1e12:
            break
    return c, sorted(facs)[len(facs) // 2], prev


# ---- 3D Poisson MG ----
def mg3d(n, seed=1, max_cycles=40):
    def smooth3(u, f, sweeps, w=6.0 / 7.0):
        m = len(u)
        for _ in range(sweeps):
            u = [[[u[i][j][k] + w / 6.0 * (f[i][j][k] - 6 * u[i][j][k] +
                    (u[i - 1][j][k] if i else 0) +
                    (u[i + 1][j][k] if i + 1 < m else 0) +
                    (u[i][j - 1][k] if j else 0) +
                    (u[i][j + 1][k] if j + 1 < m else 0) +
                    (u[i][j][k - 1] if k else 0) +
                    (u[i][j][k + 1] if k + 1 < m else 0))
                   for k in range(m)] for j in range(m)] for i in range(m)]
        return u

    def restrict3(r):
        m = len(r)
        cm = (m - 1) // 2
        out = [[[0.0] * cm for _ in range(cm)] for _ in range(cm)]
        for i in range(cm):
            for j in range(cm):
                for k in range(cm):
                    s = 0.0
                    for di in (-1, 0, 1):
                        for dj in (-1, 0, 1):
                            for dk in (-1, 0, 1):
                                w = ((2 - abs(di)) * (2 - abs(dj)) *
                                     (2 - abs(dk)) / 64.0)
                                s += w * r[2 * i + 1 + di][2 * j + 1 + dj][
                                    2 * k + 1 + dk]
                    out[i][j][k] = s
        return out

    def prolong3_add(u, e):
        cm = len(e)
        for i in range(cm):
            for j in range(cm):
                for k in range(cm):
                    for di in (-1, 0, 1):
                        for dj in (-1, 0, 1):
                            for dk in (-1, 0, 1):
                                w = ((2 - abs(di)) * (2 - abs(dj)) *
                                     (2 - abs(dk)) / 8.0)
                                u[2 * i + 1 + di][2 * j + 1 + dj][
                                    2 * k + 1 + dk] += w * e[i][j][k]
        return u

    def vcycle3(u, f):
        m = len(u)
        if m <= 3:
            return smooth3(u, f, 80)
        u = smooth3(u, f, 2)
        r = [[[f[i][j][k] - 6 * u[i][j][k] +
               (u[i - 1][j][k] if i else 0) +
               (u[i + 1][j][k] if i + 1 < m else 0) +
               (u[i][j - 1][k] if j else 0) +
               (u[i][j + 1][k] if j + 1 < m else 0) +
               (u[i][j][k - 1] if k else 0) +
               (u[i][j][k + 1] if k + 1 < m else 0)
              for k in range(m)] for j in range(m)] for i in range(m)]
        rc = [[[4.0 * v for v in row] for row in plane]
              for plane in restrict3(r)]
        cm = (m - 1) // 2
        ec = [[[0.0] * cm for _ in range(cm)] for _ in range(cm)]
        ec = vcycle3(ec, rc)
        u = prolong3_add(u, ec)
        return smooth3(u, f, 2)

    rng = random.Random(seed)
    u = [[[rng.uniform(-1, 1) for _ in range(n)] for _ in range(n)]
         for _ in range(n)]
    f = [[[0.0] * n for _ in range(n)] for _ in range(n)]
    n0 = math.sqrt(sum(v * v for plane in u for row in plane for v in row))
    prev = 1.0
    facs = []
    for c in range(1, max_cycles + 1):
        u = vcycle3(u, f)
        rel = math.sqrt(sum(v * v for plane in u for row in plane
                            for v in row)) / n0
        facs.append(rel / prev)
        prev = rel
        if rel < TOL:
            break
    return c, sorted(facs)[len(facs) // 2], prev


def main():
    n = 63 if SCALE >= 1 else 31
    cases = [
        ("const", lambda i, j: 1.0, "sample"),
        ("layer_k300_cut32", lambda i, j: 1.0 if i < 32 else 300.0, "sample"),
        ("layer_k300_cut31", lambda i, j: 1.0 if i < 31 else 300.0, "sample"),
        ("layer_k300_cut33", lambda i, j: 1.0 if i < 33 else 300.0, "sample"),
        ("layer_k300_cut32", lambda i, j: 1.0 if i < 32 else 300.0,
         "galerkin"),
        ("layer_k300_cut32", lambda i, j: 1.0 if i < 32 else 300.0,
         "harmonic"),
        ("checker16_k300", lambda i, j: 300.0 if ((i // 16) + (j // 16)) % 2
         else 1.0, "galerkin"),
        ("checker16_k300", lambda i, j: 300.0 if ((i // 16) + (j // 16)) % 2
         else 1.0, "sample"),
        ("checker8_k30", lambda i, j: 30.0 if ((i // 8) + (j // 8)) % 2
         else 1.0, "harmonic"),
        ("checker8_k30", lambda i, j: 30.0 if ((i // 8) + (j // 8)) % 2
         else 1.0, "galerkin"),
    ]
    if SCALE < 1:
        cases = cases[:3]
    for name, af, mode in cases:
        c, fac, rel = mg_run(n, af, mode)
        print(f"mg {name} mode={mode} n={n} cycles={c} "
              f"factor_med={fac:.4f} rel={rel:.3e}", flush=True)
    for eps in (0.1, 0.01, 0.001):
        c, fac, rel = mg_run(n, lambda i, j: 1.0, "sample", eps=eps)
        print(f"aniso eps={eps} full_point cycles={c} factor_med={fac:.4f} "
              f"rel={rel:.3e}", flush=True)
        c, fac, rel = semi_run(n, eps)
        print(f"aniso eps={eps} semicoarsen_y cycles={c} "
              f"factor_med={fac:.4f} rel={rel:.3e}", flush=True)
    c, fac, rel = mg3d(31 if SCALE >= 1 else 15)
    print(f"mg3d n={31 if SCALE >= 1 else 15} cycles={c} "
          f"factor_med={fac:.4f} rel={rel:.3e}", flush=True)


if __name__ == "__main__":
    main()
