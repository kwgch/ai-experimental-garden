"""exp338: follow-up Uncertainty338. OMP threshold stop when noise
level is misestimated: threshold = f*||eps||, f in grid.
Center check: n,k,m,r,reps explicit; relerr median/mean, size
median/mean separated. Same instances across f (paired).
Alternative: estimation error harmless (all f within 1.2x).
"""
import math, sys
import numpy as np

SCALE = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 338
rng = np.random.default_rng(SEED)
N, K = 256, 20
FS = [0.25, 0.5, 0.8, 1.0, 1.25, 1.6, 2.0, 4.0]


def omp_path(A, y, max_steps):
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
    for m, r in [(80, 0.1), (60, 0.1), (80, 0.03)]:
        errs = {f: [] for f in FS}; sizes = {f: [] for f in FS}
        oracle = []
        for _ in range(reps):
            A = rng.standard_normal((m, N)) / math.sqrt(m)
            x = np.zeros(N)
            x[rng.choice(N, K, replace=False)] = rng.standard_normal(K)
            Ax = A @ x
            eps = rng.standard_normal(m)
            eps *= r * np.linalg.norm(Ax) / np.linalg.norm(eps)
            y = Ax + eps
            path = omp_path(A, y, m)
            oracle.append(relerr_from(path[K - 1], x))
            for f in FS:
                thr = f * np.linalg.norm(eps)
                pick = next((e for e in path if e[1] <= thr), path[-1])
                errs[f].append(relerr_from(pick, x))
                sizes[f].append(pick[0])
        print(f"m={m} r={r} oracle_median={np.median(oracle):.4f}")
        meds = {}
        for f in FS:
            e = np.array(errs[f]); s = np.array(sizes[f])
            meds[f] = np.median(e)
            print(f"m={m} r={r} f={f} relerr_median={np.median(e):.4f} "
                  f"relerr_mean={e.mean():.4f} size_median={np.median(s):.0f} "
                  f"size_mean={s.mean():.1f}")
        best = min(meds, key=meds.get)
        print(f"m={m} r={r} best_f={best} best_median={meds[best]:.4f} "
              f"f1_over_best={meds[1.0]/meds[best]:.3f} "
              f"max_over_min={max(meds.values())/min(meds.values()):.3f}")


if __name__ == "__main__":
    main()
