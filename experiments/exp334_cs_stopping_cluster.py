"""exp334: follow-up Uncertainty333. OMP with unknown k (residual stop,
correlation-threshold stop) vs oracle/L1 at m=60,80; clustered support
(4 clusters x 5 consecutive) x AR(0.95) columns vs iid, positive-sign
robustness. n=256 k=20 reps=80.
Center check: n,k,m,reps explicit; success rate + binomial SE, relerr
median separated from success threshold statistic.
Alternative mechanism: OMP edge is only oracle-k; correlation immunity is
support-independent.
"""
import math, sys
import numpy as np
from scipy.optimize import linprog

SCALE = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 334
rng = np.random.default_rng(SEED)
N, K = 256, 20


def basis_pursuit(A, y):
    m, n = A.shape
    r = linprog(np.ones(2 * n), A_eq=np.hstack([A, -A]), b_eq=y,
                bounds=(0, None), method="highs")
    return r.x[:n] - r.x[n:]


def omp(A, y, mode):
    m, n = A.shape
    norms = np.linalg.norm(A, axis=0)
    An = A / norms
    resid = y.copy(); supp = []
    max_steps = K if mode == "oracle" else m
    for _ in range(max_steps):
        corr = np.abs(An.T @ resid)
        if mode == "corr" and supp and corr.max() < 0.05 * np.linalg.norm(y):
            break
        j = int(np.argmax(corr))
        if j in supp:
            break
        supp.append(j)
        coef, *_ = np.linalg.lstsq(A[:, supp], y, rcond=None)
        resid = y - A[:, supp] @ coef
        if mode == "resid" and np.linalg.norm(resid) < 1e-8 * np.linalg.norm(y):
            break
    x = np.zeros(n)
    if supp:
        coef, *_ = np.linalg.lstsq(A[:, supp], y, rcond=None)
        x[supp] = coef
    return x, len(supp)


def relerr(xh, x):
    return float(np.linalg.norm(xh - x) / np.linalg.norm(x))


def summ(name, errs, extra=""):
    e = np.array(errs); p = float((e < 1e-3).mean())
    se = math.sqrt(max(p * (1 - p), 0) / len(e))
    print(f"{name} success={p:.3f} SE={se:.3f} relerr_median={np.median(e):.4f} "
          f"relerr_mean={e.mean():.4f} reps={len(e)} {extra}")
    return p


def signal(support, positive=False):
    x = np.zeros(N)
    vals = rng.standard_normal(len(support))
    x[support] = np.abs(vals) if positive else vals
    return x


def clustered_support():
    starts = rng.choice(N - 5, 4, replace=False)
    # enforce separation loosely by rejection on overlap
    while len({s // 8 for s in starts}) < 4:
        starts = rng.choice(N - 5, 4, replace=False)
    return np.concatenate([np.arange(s, s + 5) for s in starts])


def main():
    reps = max(4, int(80 * SCALE))
    print(f"n={N} k={K} reps={reps} seed={SEED}")
    for m in [60, 80]:
        errs = {k: [] for k in ["l1", "oracle", "resid", "corr"]}
        sizes = {"resid": [], "corr": []}
        for _ in range(reps):
            A = rng.standard_normal((m, N)) / math.sqrt(m)
            x = signal(rng.choice(N, K, replace=False))
            y = A @ x
            errs["l1"].append(relerr(basis_pursuit(A, y), x))
            for mode in ["oracle", "resid", "corr"]:
                xh, sz = omp(A, y, mode)
                errs[mode].append(relerr(xh, x))
                if mode in sizes:
                    sizes[mode].append(sz)
        for mode in ["l1", "oracle", "resid", "corr"]:
            extra = (f"size_median={np.median(sizes[mode]):.0f} size_mean={np.mean(sizes[mode]):.1f}"
                     if mode in sizes else "")
            summ(f"m={m} {mode}", errs[mode], extra)
    # clustered support
    idx = np.arange(N)
    Sigma = 0.95 ** np.abs(idx[:, None] - idx[None, :])
    Lc = np.linalg.cholesky(Sigma + 1e-10 * np.eye(N))
    for label, corr_cols, positive in [("cluster_AR0.95", True, False),
                                       ("cluster_iid", False, False),
                                       ("cluster_AR0.95_pos", True, True)]:
        for m in [80, 100]:
            e_l1, e_omp, pred_omp = [], [], []
            for _ in range(reps):
                A = rng.standard_normal((m, N))
                if corr_cols:
                    A = A @ Lc.T
                A = A / math.sqrt(m)
                x = signal(clustered_support(), positive=positive)
                y = A @ x
                e_l1.append(relerr(basis_pursuit(A, y), x))
                xh, _ = omp(A, y, "oracle")
                e_omp.append(relerr(xh, x))
                pred_omp.append(float(np.linalg.norm(A @ (xh - x)) / np.linalg.norm(y)))
            summ(f"{label} m={m} L1", e_l1)
            summ(f"{label} m={m} OMP", e_omp,
                 f"pred_relerr_median={np.median(pred_omp):.4f}")


if __name__ == "__main__":
    main()
