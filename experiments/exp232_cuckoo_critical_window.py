"""exp232 (follow-up, Uncertainty231): cuckoo critical window scaling.

exp229 found the 2-choice failure transition at n=2000 is gradual
(alpha 0.45..0.60), consistent with a critical window of width
n^-1/3 in alpha (mean degree c=2*alpha, window c-1 ~ n^-1/3).
Here alpha = 0.5 + c * n^-1/3 for c in a fixed grid and
n = 500..32000: if the window scaling is right, failure rate as a
function of c collapses across n, failure at c=0 tends to a constant,
and the largest component at c=0 is n^(2/3) scale.
Alternative mechanism: fixed-width transition in alpha (no collapse),
or failure at alpha=0.5 vanishing/growing with n.
Centre check: bins n, items m=alpha*n, component sizes; failure is a
Bernoulli mean with SE, largest component reported as median+mean.
"""
import sys

import numpy as np


def trial(n, m, rng, need_stats=False):
    """One random graph; return (feasible, largest, untouched_frac)."""
    parent = list(range(n))
    size = [1] * n
    ecount = [0] * n
    us = rng.integers(0, n, size=m)
    vs = rng.integers(0, n, size=m)
    untouched = None
    if need_stats:
        touched = np.zeros(n, dtype=bool)
        touched[us] = True
        touched[vs] = True
        untouched = float(1.0 - touched.mean())
    largest = 1

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v in zip(us.tolist(), vs.tolist()):
        ru, rv = find(u), find(v)
        if ru == rv:
            ecount[ru] += 1
            if ecount[ru] > size[ru] and not need_stats:
                return False, None, None
        else:
            if size[ru] < size[rv]:
                ru, rv = rv, ru
            parent[rv] = ru
            size[ru] += size[rv]
            ecount[ru] += ecount[rv] + 1
            if size[ru] > largest:
                largest = size[ru]
            if ecount[ru] > size[ru] and not need_stats:
                return False, None, None
    feasible = all(ecount[r] <= size[r] for r in range(n) if parent[r] == r)
    return feasible, largest, untouched


def run_grid(n, cs, trials, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for c in cs:
        alpha = 0.5 + c * n ** (-1.0 / 3.0)
        m = int(round(alpha * n))
        fails, largest, untouched = [], [], []
        for _ in range(trials):
            feas, big, unt = trial(n, m, rng, need_stats=(c == 0.0))
            fails.append(0.0 if feas else 1.0)
            if big is not None:
                largest.append(big)
            if unt is not None:
                untouched.append(unt)
        f = np.array(fails)
        row = dict(n=n, c=c, alpha=alpha, trials=trials,
                   fail_rate=float(f.mean()),
                   fail_se=float(f.std(ddof=1) / np.sqrt(trials)))
        if largest:
            row["largest_median"] = float(np.median(largest))
            row["largest_mean"] = float(np.mean(largest))
        if untouched:
            row["untouched"] = float(np.mean(untouched))
        print(row, flush=True)
        rows.append(row)
    return rows


def c_star(rows):
    """Interpolate c where fail_rate crosses 0.5 (None if no bracket)."""
    for a, b in zip(rows, rows[1:]):
        if a["fail_rate"] <= 0.5 <= b["fail_rate"]:
            if b["fail_rate"] == a["fail_rate"]:
                return a["c"]
            t = (0.5 - a["fail_rate"]) / (b["fail_rate"] - a["fail_rate"])
            return a["c"] + t * (b["c"] - a["c"])
    return None


def main():
    smoke = "--smoke" in sys.argv
    cs = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]
    if smoke:
        run_grid(500, cs, 30, seed=232)
        return
    plan = [(500, 800), (2000, 800), (8000, 500), (32000, 300)]
    all_rows = {}
    for i, (n, trials) in enumerate(plan):
        rows = run_grid(n, cs, trials, seed=2320 + i)
        all_rows[n] = rows
        print(dict(n=n, c_star=c_star(rows)), flush=True)
    for c in cs:
        vals = [r["fail_rate"] for rows in all_rows.values()
                for r in rows if r["c"] == c]
        print(dict(c=c, fail_by_n=vals,
                   spread=max(vals) - min(vals)), flush=True)


if __name__ == "__main__":
    main()
