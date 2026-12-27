#!/usr/bin/env python3
"""Experiment 299: conjugate gradient -- condition number vs spectrum shape.

d=200 diagonal SPD, kappa=100 in all spectra: log-spaced / 5 clusters /
bulk+one outlier / exactly 5 distinct eigenvalues. CG vs steepest descent
(exact line search), iterations to A-norm error ratio <= 1e-6, b Gaussian,
30 reps. Robustness: random orthogonal rotation (d=60, dense).
Centre check: d, eigenvalue counts, kappa; mean/median/sd/SE separated.
"""
import math
import os
import random
import statistics

SMOKE = os.environ.get("SMOKE") == "1"


def summary(name, xs):
    n = len(xs)
    sd = statistics.pstdev(xs) if n > 1 else 0.0
    print(f"{name}: mean={statistics.fmean(xs):.6g} median={statistics.median(xs):.6g} "
          f"sd={sd:.4f} SE={sd / math.sqrt(n):.4f} min={min(xs):.4f} max={max(xs):.4f} n={n}")
    return statistics.fmean(xs)


def spectra(rng, d=200):
    logsp = [10 ** (2.0 * i / (d - 1)) for i in range(d)]
    centers = [10 ** (0.5 * i) for i in range(5)]
    clustered = [c * math.exp(rng.uniform(-0.01, 0.01))
                 for c in centers for _ in range(d // 5)]
    outlier = [10 ** (1.0 * i / (d - 2)) for i in range(d - 1)] + [100.0]
    exact5 = [c for c in centers for _ in range(d // 5)]
    return {"logspaced": logsp, "clustered5": clustered,
            "outlier": outlier, "exact5": exact5}


def cg_diag(lam, b, tol=1e-6, max_iter=300):
    """CG on diag(lam) x = b, x0=0. Return (iters to A-norm ratio<=tol, ratios at 10/20/50)."""
    d = len(lam)
    x = [0.0] * d
    r = list(b)
    p = list(r)
    rs = sum(v * v for v in r)
    e0 = math.sqrt(sum(b[i] * b[i] / lam[i] for i in range(d)))  # ||x*||_A
    snaps = {}
    iters = max_iter
    for k in range(1, max_iter + 1):
        Ap = [lam[i] * p[i] for i in range(d)]
        alpha = rs / sum(p[i] * Ap[i] for i in range(d))
        for i in range(d):
            x[i] += alpha * p[i]
            r[i] -= alpha * Ap[i]
        err = math.sqrt(sum(lam[i] * (b[i] / lam[i] - x[i]) ** 2 for i in range(d))) / e0
        if k in (10, 20, 50):
            snaps[k] = err
        if err <= tol and iters == max_iter:
            iters = k
            if k >= 50:
                break
        rs_new = sum(v * v for v in r)
        beta = rs_new / rs if rs > 0 else 0.0
        for i in range(d):
            p[i] = r[i] + beta * p[i]
        rs = rs_new
        if rs == 0.0:
            break
    return iters, snaps


def sd_diag(lam, b, tol=1e-6, max_iter=5000):
    d = len(lam)
    x = [0.0] * d
    e0 = math.sqrt(sum(b[i] * b[i] / lam[i] for i in range(d)))
    for k in range(1, max_iter + 1):
        r = [b[i] - lam[i] * x[i] for i in range(d)]
        Ar = [lam[i] * r[i] for i in range(d)]
        alpha = sum(v * v for v in r) / sum(r[i] * Ar[i] for i in range(d))
        for i in range(d):
            x[i] += alpha * r[i]
        err = math.sqrt(sum(lam[i] * (b[i] / lam[i] - x[i]) ** 2 for i in range(d))) / e0
        if err <= tol:
            return k
    return max_iter


def cg_dense(A, b, x_star, tol=1e-6, max_iter=200):
    d = len(b)

    def matvec(v):
        return [sum(A[i][j] * v[j] for j in range(d)) for i in range(d)]

    def anorm(e):
        Ae = matvec(e)
        return math.sqrt(max(0.0, sum(e[i] * Ae[i] for i in range(d))))

    x = [0.0] * d
    r = list(b)
    p = list(r)
    rs = sum(v * v for v in r)
    e0 = anorm(x_star)
    for k in range(1, max_iter + 1):
        Ap = matvec(p)
        alpha = rs / sum(p[i] * Ap[i] for i in range(d))
        for i in range(d):
            x[i] += alpha * p[i]
            r[i] -= alpha * Ap[i]
        err = anorm([x_star[i] - x[i] for i in range(d)]) / e0
        if err <= tol:
            return k
        rs_new = sum(v * v for v in r)
        beta = rs_new / rs if rs > 0 else 0.0
        for i in range(d):
            p[i] = r[i] + beta * p[i]
        rs = rs_new
    return max_iter


def rotation_condition(reps, seed):
    rng = random.Random(seed)
    d = 60
    diffs = []
    for _ in range(reps):
        lam = [10 ** (2.0 * i / (d - 1)) for i in range(d)]
        b = [rng.gauss(0, 1) for _ in range(d)]
        it_diag, _ = cg_diag(lam, b)
        # random orthogonal Q via Gram-Schmidt on Gaussian columns
        cols = [[rng.gauss(0, 1) for _ in range(d)] for _ in range(d)]
        q = []
        for c in cols:
            v = list(c)
            for u in q:
                dot = sum(v[i] * u[i] for i in range(d))
                for i in range(d):
                    v[i] -= dot * u[i]
            nrm = math.sqrt(sum(v[i] * v[i] for i in range(d)))
            q.append([v[i] / nrm for i in range(d)])
        # A = Q diag(lam) Q^T ; b_rot = Q b ; x*_rot = Q (b/lam)
        A = [[sum(q[m][i] * lam[m] * q[m][j] for m in range(d))
              for j in range(d)] for i in range(d)]
        b_rot = [sum(q[m][i] * b[m] for m in range(d)) for i in range(d)]
        xs_rot = [sum(q[m][i] * b[m] / lam[m] for m in range(d)) for i in range(d)]
        it_dense = cg_dense(A, b_rot, xs_rot)
        diffs.append(it_dense - it_diag)
    print(f"-- rotation robustness d={d} kappa=100 reps={reps}")
    summary("iter_diff_dense_minus_diag", diffs)


def main():
    reps = 5 if SMOKE else 30
    rng = random.Random(29901)
    cg_iters, sd_iters = {}, {}
    snaps = {}
    for _ in range(reps):
        spec = spectra(rng)
        b = [rng.gauss(0, 1) for _ in range(200)]
        for name, lam in spec.items():
            it, sn = cg_diag(lam, b)
            cg_iters.setdefault(name, []).append(it)
            for k, v in sn.items():
                snaps.setdefault((name, k), []).append(v)
            if name in ("logspaced", "clustered5"):
                sd_iters.setdefault(name, []).append(sd_diag(lam, b))
    print(f"-- d=200 kappa=100 reps={reps} tol A-norm ratio 1e-6")
    for name in ("logspaced", "clustered5", "outlier", "exact5"):
        summary(f"CG iters {name}", cg_iters[name])
        for k in (10, 20, 50):
            if (name, k) in snaps:
                summary(f"CG A-norm ratio {name} k={k}", snaps[(name, k)])
    for name in ("logspaced", "clustered5"):
        summary(f"SD iters {name}", sd_iters[name])
    cg_ratio = statistics.fmean(cg_iters["clustered5"]) / statistics.fmean(cg_iters["logspaced"])
    sd_ratio = statistics.fmean(sd_iters["clustered5"]) / statistics.fmean(sd_iters["logspaced"])
    print(f"CG iter ratio clustered/logspaced = {cg_ratio:.4f}")
    print(f"SD iter ratio clustered/logspaced = {sd_ratio:.4f}")
    # alt seed headline check
    rng2 = random.Random(29902)
    alt = []
    for _ in range(reps):
        spec = spectra(rng2)
        b = [rng2.gauss(0, 1) for _ in range(200)]
        alt.append(cg_diag(spec["logspaced"], b)[0])
    summary("CG iters logspaced altseed", alt)
    rotation_condition(3 if SMOKE else 10, seed=29903)


if __name__ == "__main__":
    main()
