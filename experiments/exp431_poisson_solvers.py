"""exp431: Poisson反復解法はJacobi/GSで反復数がn^2・SORでn・多重格子で
n無依存か — 異方性で点平滑化MGが崩れ線平滑化で戻るか、係数跳び頑健性。

2D Poisson (4u-近傍=f), n=15..255, tol相対誤差1e-6。
代替機構: SOR最適omega公式は異方性・係数跳びでも普遍 / MG収束因子は
問題によらず小さい。
中心チェック: 純モード(固有ベクトル)とランダム初期誤差を分離、反復数と
仕事量(細格子掃引換算)を分離、平均でなく決定的反復数。
"""
import math
import os
import random

SCALE = float(os.environ.get("SCALE", "1"))
TOL = 1e-6


def spectral_counts(n):
    h = 1.0 / (n + 1)
    rho_j = math.cos(math.pi * h)
    it = lambda r: math.ceil(math.log(TOL) / math.log(r))
    om = 2.0 / (1.0 + math.sin(math.pi * h))
    return dict(n=n, rho_j=rho_j, it_j=it(rho_j), it_gs=it(rho_j ** 2),
                omega_opt=om, rho_sor=om - 1.0, it_sor=it(om - 1.0))


def sor_rho(n, omega):
    """Young: (rho+omega-1)^2 = rho omega^2 mu^2, mu=cos(pi h)."""
    mu = math.cos(math.pi / (n + 1))
    if omega <= 2.0 / (1.0 + math.sin(math.pi / (n + 1))):
        b = omega * mu
        return ((b + math.sqrt(max(b * b - 4 * (omega - 1), 0.0))) / 2) ** 2
    return omega - 1.0


def make_grid(n, mode, seed=1):
    if mode == "pure":
        return [[math.sin(math.pi * (i + 1) / (n + 1)) *
                 math.sin(math.pi * (j + 1) / (n + 1))
                 for j in range(n)] for i in range(n)]
    rng = random.Random(seed)
    return [[rng.uniform(-1, 1) for _ in range(n)] for _ in range(n)]


def norm(u):
    return math.sqrt(sum(v * v for row in u for v in row))


def iterate(n, method, omega=1.0, init="pure", seed=1, maxit=200000):
    """Solve Au=0 with initial error u0 (f=0), count iters to rel tol."""
    u = make_grid(n, init, seed)
    n0 = norm(u)
    for it in range(1, maxit + 1):
        if method == "jacobi":
            u = [[omega * 0.25 * ((u[i - 1][j] if i else 0) +
                                  (u[i + 1][j] if i + 1 < n else 0) +
                                  (u[i][j - 1] if j else 0) +
                                  (u[i][j + 1] if j + 1 < n else 0)) +
                  (1 - omega) * u[i][j] for j in range(n)] for i in range(n)]
        elif method in ("gs", "sor", "rbgs"):
            colors = [0, 1] if method == "rbgs" else [None]
            for c in colors:
                for i in range(n):
                    ui = u[i]
                    for j in range(n):
                        if c is not None and (i + j) % 2 != c:
                            continue
                        s = ((u[i - 1][j] if i else 0) +
                             (u[i + 1][j] if i + 1 < n else 0) +
                             (ui[j - 1] if j else 0) +
                             (ui[j + 1] if j + 1 < n else 0))
                        ui[j] = (1 - omega) * ui[j] + omega * 0.25 * s
        if it % 5 == 0 or it < 20:
            if norm(u) / n0 < TOL:
                # refine: it may overshoot by <5; acceptable, report it
                return it, norm(u) / n0
    return maxit, norm(u) / n0


# ---- multigrid ----
def smooth(u, f, eps, sweeps, kind="point", work=None):
    n = len(u)
    diag = 2.0 * (eps + 1.0)
    for _ in range(sweeps):
        if work is not None:
            work[0] += n * n
        if kind == "point":
            w = 0.8
            u = [[u[i][j] + w / diag * (f[i][j] - diag * u[i][j] +
                  eps * ((u[i - 1][j] if i else 0) +
                         (u[i + 1][j] if i + 1 < n else 0)) +
                  ((u[i][j - 1] if j else 0) +
                   (u[i][j + 1] if j + 1 < n else 0)))
                  for j in range(n)] for i in range(n)]
        else:  # line along y (strong direction when eps<<1), zebra in x
            for parity in (0, 1):
                for i in range(parity, n, 2):
                    # tridiagonal diag, off -1, rhs f + eps*(left+right)
                    rhs = [f[i][j] + eps * ((u[i - 1][j] if i else 0) +
                                            (u[i + 1][j] if i + 1 < n else 0))
                           for j in range(n)]
                    cp = [0.0] * n
                    dp = [0.0] * n
                    cp[0] = -1.0 / diag
                    dp[0] = rhs[0] / diag
                    for j in range(1, n):
                        m = diag + cp[j - 1]
                        cp[j] = -1.0 / m if j + 1 < n else 0.0
                        dp[j] = (rhs[j] + dp[j - 1]) / m
                    u[i][n - 1] = dp[n - 1]
                    for j in range(n - 2, -1, -1):
                        u[i][j] = dp[j] - cp[j] * u[i][j + 1]
    return u


def residual(u, f, eps):
    n = len(u)
    diag = 2.0 * (eps + 1.0)
    return [[f[i][j] - diag * u[i][j] +
             eps * ((u[i - 1][j] if i else 0) + (u[i + 1][j] if i + 1 < n else 0)) +
             ((u[i][j - 1] if j else 0) + (u[i][j + 1] if j + 1 < n else 0))
             for j in range(n)] for i in range(n)]


def restrict_fw(r):
    n = len(r)
    m = (n - 1) // 2
    out = [[0.0] * m for _ in range(m)]
    for i in range(m):
        for j in range(m):
            ci, cj = 2 * i + 1, 2 * j + 1
            s = 4 * r[ci][cj]
            s += 2 * (r[ci - 1][cj] + r[ci + 1][cj] + r[ci][cj - 1] + r[ci][cj + 1])
            s += (r[ci - 1][cj - 1] + r[ci - 1][cj + 1] +
                  r[ci + 1][cj - 1] + r[ci + 1][cj + 1])
            out[i][j] = s / 16.0
    return out


def prolong_add(u, e):
    n = len(u)
    m = len(e)
    for i in range(m):
        for j in range(m):
            ci, cj = 2 * i + 1, 2 * j + 1
            v = e[i][j]
            u[ci][cj] += v
            u[ci - 1][cj] += v / 2
            u[ci + 1][cj] += v / 2
            u[ci][cj - 1] += v / 2
            u[ci][cj + 1] += v / 2
            u[ci - 1][cj - 1] += v / 4
            u[ci - 1][cj + 1] += v / 4
            u[ci + 1][cj - 1] += v / 4
            u[ci + 1][cj + 1] += v / 4
    return u


def vcycle(u, f, eps, kind="point", work=None, coeff=None):
    n = len(u)
    if n <= 3:
        for _ in range(50):
            u = smooth(u, f, eps, 1, kind, work)
        return u
    u = smooth(u, f, eps, 2, kind, work)
    r = residual(u, f, eps)
    rc = restrict_fw(r)
    # coarse operator rediscretized: A_c e = R r, but A_h scaled by h^2 form
    # needs factor 4 (h doubles) to match prolongation scaling
    rc = [[4.0 * v for v in row] for row in rc]
    ec = [[0.0] * len(rc) for _ in range(len(rc))]
    ec = vcycle(ec, rc, eps, kind, work)
    u = prolong_add(u, ec)
    u = smooth(u, f, eps, 2, kind, work)
    return u


def mg_run(n, eps=1.0, kind="point", seed=1, max_cycles=200):
    rng = random.Random(seed)
    u = [[rng.uniform(-1, 1) for _ in range(n)] for _ in range(n)]
    f = [[0.0] * n for _ in range(n)]
    n0 = norm(u)
    work = [0]
    factors = []
    prev = 1.0
    for c in range(1, max_cycles + 1):
        u = vcycle(u, f, eps, kind, work)
        rel = norm(u) / n0
        factors.append(rel / prev)
        prev = rel
        if rel < TOL:
            return dict(cycles=c, factor=factors[-1],
                        factor_med=sorted(factors)[len(factors) // 2],
                        work_units=work[0] / (n * n), rel=rel)
    return dict(cycles=max_cycles, factor=factors[-1],
                factor_med=sorted(factors)[len(factors) // 2],
                work_units=work[0] / (n * n), rel=prev)


def main():
    ns = [15, 31, 63, 127, 255] if SCALE >= 1 else [15, 31]
    for n in ns:
        s = spectral_counts(n)
        print(f"spectral n={n} rhoJ={s['rho_j']:.6f} itJ={s['it_j']} "
              f"itGS={s['it_gs']} omega_opt={s['omega_opt']:.4f} "
              f"itSOR={s['it_sor']} workJ_M={s['it_j']*n*n/1e6:.1f} "
              f"workSOR_M={s['it_sor']*n*n/1e6:.2f}", flush=True)
    # full-grid verification n=31 pure + random, red-black
    for method, om, init in [("jacobi", 1.0, "pure"), ("gs", 1.0, "pure"),
                             ("rbgs", 1.0, "pure"), ("jacobi", 1.0, "random"),
                             ("sor", spectral_counts(31)["omega_opt"], "random")]:
        it, rel = iterate(31, method, om, init)
        print(f"full n=31 {method} om={om:.3f} init={init} it={it} rel={rel:.2e}",
              flush=True)
    if SCALE >= 1:
        s63 = spectral_counts(63)
        it, rel = iterate(63, "sor", s63["omega_opt"], "random")
        print(f"full n=63 sor_opt init=random it={it} rel={rel:.2e}", flush=True)
        for om in [1.7, 1.8, s63["omega_opt"], 1.95, 1.97, 1.99]:
            r = sor_rho(63, om)
            itf = math.ceil(math.log(TOL) / math.log(r))
            it2, _ = iterate(63, "sor", om, "pure")
            print(f"sor_sweep n=63 omega={om:.4f} rho={r:.4f} "
                  f"it_formula={itf} it_full={it2}", flush=True)
    # checkerboard smoothing
    n = 31
    for om in [1.0, 0.8, 2 / 3]:
        u = [[(1.0 if (i + j) % 2 == 0 else -1.0) for j in range(n)]
             for i in range(n)]
        n0 = norm(u)
        # one weighted Jacobi sweep, f=0, eps=1 via smooth()
        u2 = smooth([row[:] for row in u], [[0.0] * n for _ in range(n)],
                    1.0, 1, "point")
        # smooth() hardcodes w=0.8; do manual for other om
        if om != 0.8:
            u2 = [[(1 - om) * u[i][j] + om * 0.25 *
                   ((u[i - 1][j] if i else 0) + (u[i + 1][j] if i + 1 < n else 0) +
                    (u[i][j - 1] if j else 0) + (u[i][j + 1] if j + 1 < n else 0))
                   for j in range(n)] for i in range(n)]
        print(f"checkerboard jacobi omega={om:.3f} factor={norm(u2)/n0:.4f}",
              flush=True)
    # anisotropic Jacobi full grid: asymptotic rho vs smoothing separation
    for eps in [1.0, 0.01]:
        n = 31
        u = make_grid(n, "pure")
        n0 = norm(u)
        diag = 2 * (eps + 1)
        it = 0
        while norm(u) / n0 >= TOL and it < 20000:
            u = [[(eps * ((u[i - 1][j] if i else 0) +
                          (u[i + 1][j] if i + 1 < n else 0)) +
                   ((u[i][j - 1] if j else 0) +
                    (u[i][j + 1] if j + 1 < n else 0))) / diag
                  for j in range(n)] for i in range(n)]
            it += 1
        print(f"aniso_jacobi n=31 eps={eps} it={it}", flush=True)
    mgns = [63, 127, 255] if SCALE >= 1 else [31, 63]
    for n in mgns:
        r = mg_run(n)
        print(f"mg n={n} cycles={r['cycles']} factor_med={r['factor_med']:.4f} "
              f"work_units={r['work_units']:.1f}", flush=True)
    for eps in [0.1, 0.01, 0.001]:
        r = mg_run(63, eps=eps, max_cycles=60)
        print(f"mg_aniso n=63 eps={eps} cycles={r['cycles']} "
              f"factor_med={r['factor_med']:.4f} rel={r['rel']:.2e}", flush=True)
        r2 = mg_run(63, eps=eps, kind="line", max_cycles=60)
        print(f"mg_line n=63 eps={eps} cycles={r2['cycles']} "
              f"factor_med={r2['factor_med']:.4f} work_units={r2['work_units']:.1f}",
              flush=True)


if __name__ == "__main__":
    main()
