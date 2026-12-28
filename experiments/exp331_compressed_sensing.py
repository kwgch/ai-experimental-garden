"""exp331: compressed sensing phase transition.
n=256, k=20, A entries N(0,1/m), m in {60,80,100,120,140}, reps=60.
Methods on identical instances: basis pursuit (L1, exact linprog),
OMP (k steps), min-norm L2 (alternative mechanism).
Robustness: nonnegative signal + x>=0, AR(0.7) column correlation,
measurement noise with LASSO (FISTA).
Center check: n, k, m, reps explicit; success rate with binomial SE,
relative error mean/median separated (success is a threshold statistic,
mean relerr is tail-dominated near the transition).
"""
import math, sys
import numpy as np
from scipy.optimize import linprog

SCALE = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 331
rng = np.random.default_rng(SEED)
N, K = 256, 20


def make_signal(nonneg=False):
    x = np.zeros(N)
    supp = rng.choice(N, K, replace=False)
    vals = rng.standard_normal(K)
    x[supp] = np.abs(vals) if nonneg else vals
    return x


def basis_pursuit(A, y, nonneg=False):
    m, n = A.shape
    if nonneg:
        r = linprog(np.ones(n), A_eq=A, b_eq=y, bounds=(0, None),
                    method="highs")
        return r.x
    c = np.ones(2 * n)
    Aeq = np.hstack([A, -A])
    r = linprog(c, A_eq=Aeq, b_eq=y, bounds=(0, None), method="highs")
    return r.x[:n] - r.x[n:]


def omp(A, y, k=K):
    m, n = A.shape
    norms = np.linalg.norm(A, axis=0)
    An = A / norms
    resid = y.copy()
    supp = []
    for _ in range(k):
        j = int(np.argmax(np.abs(An.T @ resid)))
        if j in supp:
            break
        supp.append(j)
        coef, *_ = np.linalg.lstsq(A[:, supp], y, rcond=None)
        resid = y - A[:, supp] @ coef
    x = np.zeros(n)
    coef, *_ = np.linalg.lstsq(A[:, supp], y, rcond=None)
    x[supp] = coef
    return x


def min_norm(A, y):
    return A.T @ np.linalg.solve(A @ A.T, y)


def lasso_fista(A, y, lam=0.015, iters=2000):
    L = float(np.linalg.eigvalsh(A.T @ A)[-1])
    x = np.zeros(A.shape[1]); z = x.copy(); t = 1.0
    for _ in range(iters):
        g = A.T @ (A @ z - y)
        xn = np.sign(z - g / L) * np.maximum(np.abs(z - g / L) - lam / L, 0)
        tn = 0.5 * (1 + math.sqrt(1 + 4 * t * t))
        z = xn + ((t - 1) / tn) * (xn - x)
        x, t = xn, tn
    return x


def relerr(xh, x):
    return float(np.linalg.norm(xh - x) / np.linalg.norm(x))


def summ_rate(name, errs):
    e = np.array(errs)
    p = float((e < 1e-3).mean())
    se = math.sqrt(max(p * (1 - p), 0.0) / len(e))
    print(f"{name} success={p:.3f} SE={se:.3f} relerr_mean={e.mean():.4f} "
          f"relerr_median={np.median(e):.2e} reps={len(e)}")
    return p


def main():
    reps = max(4, int(60 * SCALE))
    print(f"n={N} k={K} reps={reps} seed={SEED} "
          f"m_crit_guess={2*K*math.log(N/K):.1f}")
    succ = {}
    for m in [50, 60, 70, 80, 90, 100, 120, 140]:
        e_l1, e_omp, e_l2 = [], [], []
        for _ in range(reps):
            A = rng.standard_normal((m, N)) / math.sqrt(m)
            x = make_signal()
            y = A @ x
            e_l1.append(relerr(basis_pursuit(A, y), x))
            e_omp.append(relerr(omp(A, y), x))
            if m == 120:
                e_l2.append(relerr(min_norm(A, y), x))
        succ[m] = summ_rate(f"m={m} L1", e_l1)
        po = summ_rate(f"m={m} OMP", e_omp)
        print(f"m={m} diff_L1_minus_OMP={succ[m]-po:.3f}")
        if e_l2:
            e = np.array(e_l2)
            print(f"m=120 minnormL2 relerr_mean={e.mean():.4f} "
                  f"median={np.median(e):.4f} sd={e.std(ddof=1):.4f} "
                  f"theory_sqrt(1-m/n)={math.sqrt(1-120/N):.4f}")
    print(f"sharpness succ140-succ60={succ[140]-succ[60]:.3f}")
    # nonnegative robustness
    for m in [40, 60, 80]:
        errs = []
        for _ in range(reps):
            A = rng.standard_normal((m, N)) / math.sqrt(m)
            x = make_signal(nonneg=True)
            errs.append(relerr(basis_pursuit(A, A @ x, nonneg=True), x))
        summ_rate(f"nonneg m={m} L1x>=0", errs)
    # correlated columns robustness
    idx = np.arange(N)
    Sigma = 0.7 ** np.abs(idx[:, None] - idx[None, :])
    Lc = np.linalg.cholesky(Sigma)
    for m in [100, 120, 140]:
        errs = []
        for _ in range(reps):
            A = (rng.standard_normal((m, N)) @ Lc.T) / math.sqrt(m)
            x = make_signal()
            errs.append(relerr(basis_pursuit(A, A @ x), x))
        summ_rate(f"corrAR0.7 m={m} L1", errs)
    # noise robustness
    m = 120
    errs, f1s = [], []
    for _ in range(reps):
        A = rng.standard_normal((m, N)) / math.sqrt(m)
        x = make_signal()
        y = A @ x + 0.01 * rng.standard_normal(m)
        xh = lasso_fista(A, y)
        errs.append(relerr(xh, x))
        est = set(np.where(np.abs(xh) > 1e-3)[0].tolist())
        true = set(np.where(x != 0)[0].tolist())
        tp = len(est & true)
        prec = tp / max(len(est), 1); rec = tp / len(true)
        f1s.append(2 * prec * rec / max(prec + rec, 1e-12))
    e = np.array(errs)
    print(f"noise m=120 LASSO relerr_mean={e.mean():.4f} "
          f"median={np.median(e):.4f} sd={e.std(ddof=1):.4f} "
          f"supportF1_mean={np.mean(f1s):.3f}")
    # known-solution check: k=1 recovered exactly at m=50
    A = rng.standard_normal((50, N)) / math.sqrt(50)
    x = np.zeros(N); x[7] = 2.0
    print(f"known k=1 L1 relerr={relerr(basis_pursuit(A, A @ x), x):.2e}")


if __name__ == "__main__":
    main()
