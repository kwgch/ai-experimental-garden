#!/usr/bin/env python3
"""exp179: random transpositions cutoff at 0.5 n log n.

Predictions 1093-1100 recorded before running.
Each step picks i,j iid uniform in [0,n) and swaps positions i,j.
Untouched count U: E[U] = n(1-1/n)^{2t} ~ n^{1-2c} at t=c n log n,
so U crosses O(1) at c=0.5 (cutoff centre). Fixed points ~ 1+U.
Alternative mechanisms: Fisher-Yates-type randomisation would mix
by t~n (c~1/log n, U~0 already); adjacent-only transpositions give
each card a random walk with variance ~2t/n=log n, displacement
O(sqrt(log n)) instead of uniform ~n/3.
Centre check: positions n, steps t; mean/P(U=0)/median separated.
Trials vectorised with numpy; snapshots along one trajectory.
"""
import math, sys
import numpy as np

CS = [0.25, 0.4, 0.5, 0.6, 0.75, 1.0]

def cycles_of(perm):
    seen = [False] * len(perm)
    c = 0
    for s in range(len(perm)):
        if not seen[s]:
            c += 1
            x = s
            while not seen[x]:
                seen[x] = True
                x = perm[x]
    return c

def run(n, trials, seed, adjacent=False):
    rng = np.random.default_rng(seed)
    perm = np.tile(np.arange(n), (trials, 1))  # perm[trial, position] = card
    touched = np.zeros((trials, n), dtype=bool)
    rows = np.arange(trials)
    targets = {c: int(round(c * n * math.log(n))) for c in CS}
    out = {}
    t = 0
    for c in CS:
        while t < targets[c]:
            if adjacent:
                i = rng.integers(0, n - 1, trials)
                j = i + 1
            else:
                i = rng.integers(0, n, trials)
                j = rng.integers(0, n, trials)
            a = perm[rows, i].copy()
            perm[rows, i] = perm[rows, j]
            perm[rows, j] = a
            touched[rows, i] = True
            touched[rows, j] = True
            t += 1
        u = (~touched).sum(axis=1)
        fixed = (perm == np.arange(n)).sum(axis=1)
        # displacement of card k: position where perm == k
        pos = np.empty_like(perm)
        np.put_along_axis(pos, perm, np.tile(np.arange(n), (trials, 1)), axis=1)
        disp = np.abs(pos - np.arange(n)).mean(axis=1)
        out[c] = dict(u_mean=float(u.mean()), u_se=float(u.std() / math.sqrt(trials)),
                      u_p0=float((u == 0).mean()), u_med=float(np.median(u)),
                      fixed_mean=float(fixed.mean()),
                      fixed_se=float(fixed.std() / math.sqrt(trials)),
                      disp_mean=float(disp.mean()),
                      disp_se=float(disp.std() / math.sqrt(trials)))
        if c == 1.0 and not adjacent and n == 200:
            cyc = [cycles_of(perm[k].tolist()) for k in range(min(trials, 1000))]
            out[c]["cycles_mean"] = float(np.mean(cyc))
            out[c]["cycles_se"] = float(np.std(cyc) / math.sqrt(len(cyc)))
        r = out[c]
        print(f"n={n} {'adj' if adjacent else 'rt'} c={c} t={t} trials={trials} "
              f"U={r['u_mean']:.4f}(SE{r['u_se']:.4f}) P0={r['u_p0']:.4f} Umed={r['u_med']:.0f} "
              f"fixed={r['fixed_mean']:.4f}(SE{r['fixed_se']:.4f}) "
              f"disp={r['disp_mean']:.3f}(SE{r['disp_se']:.3f})"
              + (f" cycles={r['cycles_mean']:.3f}(SE{r['cycles_se']:.3f})" if "cycles_mean" in r else ""),
              flush=True)
    return out

def main():
    if "--smoke" in sys.argv:
        run(50, 200, 1)
        return
    run(50, 4000, 20261226)
    run(200, 4000, 20261227)
    run(200, 2000, 999)  # alt seed
    run(800, 2000, 20261228)
    run(200, 2000, 20261229, adjacent=True)

if __name__ == "__main__":
    main()
