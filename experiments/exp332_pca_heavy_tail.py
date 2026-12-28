"""exp332 followup (Uncertainty331): PCA spike under heavy tails.
d=200, n=400, l=2 (exp329: t3 cos2 median 0.0026, Gaussian theory 0.696).
df sweep {3,4,5,8,20,gauss}; robust variants at t3: spatial sign
(row-normalized), trim top 5% row norms, coordinate winsorize +-3.
Robustness: n=4000 at t3, l=5 at t3.
Center check: d, n, l, df explicit; cos2/ev mean/median/sd/SE separated
(heavy tail breaks the mean, median is the headline).
"""
import math, sys
import numpy as np

SCALE = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 332
rng = np.random.default_rng(SEED)


def gen(d, n, l, df):
    if df is None:
        X = rng.standard_normal((n, d))
    else:
        X = rng.standard_t(df, (n, d)) / math.sqrt(df / (df - 2.0))
    if l > 0:
        X[:, 0] *= math.sqrt(1.0 + l)
    return X


def top_cos2_ev(X, method="plain"):
    n = X.shape[0]
    if method == "spatial":
        Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
        S = Xn.T @ Xn / n
    elif method == "trim5":
        norms = np.linalg.norm(X, axis=1)
        keep = norms <= np.quantile(norms, 0.95)
        Xk = X[keep]
        S = Xk.T @ Xk / len(Xk)
    elif method == "winsor3":
        Xw = np.clip(X, -3.0, 3.0)
        S = Xw.T @ Xw / n
    else:
        S = X.T @ X / n
    w, V = np.linalg.eigh(S)
    return float(V[0, -1] ** 2), float(w[-1])


def run(d, n, l, df, reps, method="plain"):
    cs, ev = [], []
    for _ in range(reps):
        c, e = top_cos2_ev(gen(d, n, l, df), method)
        cs.append(c); ev.append(e)
    return np.array(cs), np.array(ev)


def summ(name, cs, ev):
    print(f"{name} cos2_mean={cs.mean():.4f} cos2_median={np.median(cs):.4f} "
          f"cos2_sd={cs.std(ddof=1):.4f} "
          f"SE={cs.std(ddof=1)/math.sqrt(len(cs)):.4f} "
          f"ev_mean={ev.mean():.3f} ev_median={np.median(ev):.3f} reps={len(cs)}")


def main():
    reps = max(10, int(200 * SCALE))
    d, n, l = 200, 400, 2.0
    c = d / n
    theory = (1 - c / l**2) / (1 + c / l)
    print(f"d={d} n={n} l={l} reps={reps} seed={SEED} gauss_theory_cos2={theory:.4f}")
    for df in [3.0, 3.5, 4.0, 5.0, 8.0, 20.0, None]:
        cs, ev = run(d, n, l, df, reps)
        summ(f"plain df={df}", cs, ev)
    for method in ["spatial", "trim5", "winsor3"]:
        cs, ev = run(d, n, l, 3.0, reps, method)
        summ(f"t3 {method}", cs, ev)
    # robustness: 10x samples at t3
    reps_big = max(10, int(60 * SCALE))
    cs, ev = run(d, 4000, l, 3.0, reps_big)
    summ("t3 n=4000 plain (gauss theory 0.963)", cs, ev)
    cs, ev = run(d, 4000, l, None, reps_big)
    summ("gauss n=4000 plain", cs, ev)
    # robustness: stronger spike at t3
    cs, ev = run(d, n, 5.0, 3.0, reps)
    summ("t3 l=5 plain (gauss theory 0.891)", cs, ev)
    # known-solution check
    cs, ev = run(50, 500, 100.0, None, 20)
    summ("known huge spike gauss", cs, ev)


if __name__ == "__main__":
    main()
