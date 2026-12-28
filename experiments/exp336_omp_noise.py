"""exp336: follow-up Uncertainty336. Residual-stop OMP under noise.
n=256 k=20 m=60/80 reps=80, noise ratio r=||eps||/||Ax||.
Methods on same instances: oracle-k, exact residual stop (1e-8),
threshold stops ||resid||<=c*||eps|| for c in {0.5,1,1.5,2}.
Center check: n,k,m,r,reps explicit; relerr median/mean and size
median/mean separated (overfit tail inflates mean).
Alternative mechanism: residual-stop edge survives noise unchanged.
"""
import math, sys
import numpy as np

SCALE = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 336
rng = np.random.default_rng(SEED)
N, K = 256, 20


def omp_path(A, y, max_steps):
    """Return list of (size, resid_norm, coef_on_support, support)."""
    norms = np.linalg.norm(A, axis=0)
    An = A / norms
    resid = y.copy(); supp = []; out = []
    for _ in range(max_steps):
        corr = np.abs(An.T @ resid)
        corr[supp] = -1
        j = int(np.argmax(corr))
        supp.append(j)
        coef, *_ = np.linalg.lstsq(A[:, supp], y, rcond=None)
        resid = y - A[:, supp] @ coef
        out.append((len(supp), float(np.linalg.norm(resid)),
                    coef.copy(), list(supp)))
    return out


def relerr_from(entry, x):
    _, _, coef, supp = entry
    xh = np.zeros(N); xh[supp] = coef
    return float(np.linalg.norm(xh - x) / np.linalg.norm(x))


def main():
    reps = max(4, int(80 * SCALE))
    print(f"n={N} k={K} reps={reps} seed={SEED}")
    for m in [60, 80]:
        for r in [0.01, 0.03, 0.1, 0.3]:
            if m == 80 and r != 0.1:
                continue
            methods = ["oracle", "exact", "c0.5", "c1.0", "c1.5", "c2.0"]
            errs = {k: [] for k in methods}
            sizes = {k: [] for k in methods}
            for _ in range(reps):
                A = rng.standard_normal((m, N)) / math.sqrt(m)
                x = np.zeros(N)
                x[rng.choice(N, K, replace=False)] = rng.standard_normal(K)
                Ax = A @ x
                eps = rng.standard_normal(m)
                eps *= r * np.linalg.norm(Ax) / np.linalg.norm(eps)
                y = Ax + eps
                path = omp_path(A, y, m)
                picks = {"oracle": path[K - 1], "exact": path[-1]}
                for c in [0.5, 1.0, 1.5, 2.0]:
                    thr = c * np.linalg.norm(eps)
                    pick = next((e for e in path if e[1] <= thr), path[-1])
                    picks[f"c{c}"] = pick
                for k in methods:
                    errs[k].append(relerr_from(picks[k], x))
                    sizes[k].append(picks[k][0])
            for k in methods:
                e = np.array(errs[k]); s = np.array(sizes[k])
                se_med = 1.2533 * e.std() / math.sqrt(len(e))
                print(f"m={m} r={r} {k} relerr_median={np.median(e):.4f} "
                      f"relerr_mean={e.mean():.4f} approx_se={se_med:.4f} "
                      f"size_median={np.median(s):.0f} size_mean={s.mean():.1f}")


if __name__ == "__main__":
    main()
