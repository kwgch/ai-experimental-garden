"""exp229: cuckoo hashing threshold at load 0.5.

Items = edges, bins = vertices of a random graph with m=alpha*n edges.
Placement exists iff every component is a pseudoforest (edges <= vertices),
so failure jumps at c=2*alpha=1 even though e^{-2alpha} of bins are never
chosen. Alternative mechanism (independent bin occupancy / max-load view)
predicts success persists at alpha=0.55 since most bins are empty after
placement; the component mechanism predicts failure ~1.
Robustness: 3-choice cuckoo (threshold ~0.918) via bipartite matching,
sequential insertion displacement (shortest augmenting path) lengths.
Centre check: bins n, items m, component sizes; failure is a Bernoulli
mean with SE, largest component / displacement reported as mean+median
(heavy tails).
"""
import sys
from collections import deque

import numpy as np


def component_stats(n, edges):
    """Return (feasible, largest_component, untouched_fraction)."""
    parent = list(range(n))
    size = [1] * n
    ecount = [0] * n
    touched = np.zeros(n, dtype=bool)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v in edges:
        touched[u] = touched[v] = True
        ru, rv = find(u), find(v)
        if ru == rv:
            ecount[ru] += 1
        else:
            if size[ru] < size[rv]:
                ru, rv = rv, ru
            parent[rv] = ru
            size[ru] += size[rv]
            ecount[ru] += ecount[rv] + 1
    feasible = all(ecount[r] <= size[r] for r in range(n) if parent[r] == r)
    largest = max(size[r] for r in range(n) if parent[r] == r)
    return feasible, largest, float(1.0 - touched.mean())


def run_two_choice(n, alpha, trials, seed):
    rng = np.random.default_rng(seed)
    m = int(round(alpha * n))
    fails, largest, untouched = [], [], []
    for _ in range(trials):
        edges = rng.integers(0, n, size=(m, 2))
        feas, big, unt = component_stats(n, edges)
        fails.append(0.0 if feas else 1.0)
        largest.append(big)
        untouched.append(unt)
    f = np.array(fails)
    out = dict(kind="2choice", n=n, alpha=alpha, trials=trials,
               fail_rate=float(f.mean()),
               fail_se=float(f.std(ddof=1) / np.sqrt(trials)),
               largest_median=float(np.median(largest)),
               largest_mean=float(np.mean(largest)),
               untouched=float(np.mean(untouched)))
    print(out, flush=True)
    return out


def matching_feasible(choices, n_bins):
    """Kuhn augmenting paths; choices[i] = candidate bins for item i."""
    match_bin = [-1] * n_bins  # bin -> item
    seen = [0] * n_bins
    stamp = [0]

    def try_k(i):
        for b in choices[i]:
            if seen[b] == stamp[0]:
                continue
            seen[b] = stamp[0]
            if match_bin[b] < 0 or try_k(match_bin[b]):
                match_bin[b] = i
                return True
        return False

    sys.setrecursionlimit(100000)
    for i in range(len(choices)):
        stamp[0] += 1
        if not try_k(i):
            return False
    return True


def run_d_choice(n, alpha, d, trials, seed):
    rng = np.random.default_rng(seed)
    m = int(round(alpha * n))
    fails = []
    for _ in range(trials):
        choices = rng.integers(0, n, size=(m, d)).tolist()
        fails.append(0.0 if matching_feasible(choices, n) else 1.0)
    f = np.array(fails)
    out = dict(kind=f"{d}choice", n=n, alpha=alpha, trials=trials,
               fail_rate=float(f.mean()),
               fail_se=float(f.std(ddof=1) / np.sqrt(trials)))
    print(out, flush=True)
    return out


def displacement_trial(n, alpha, rng):
    """Sequential insertion; BFS shortest augmenting path in the
    item-bin bipartite graph. Returns (mean displacements per insertion,
    max displacements, success)."""
    m = int(round(alpha * n))
    choices = rng.integers(0, n, size=(m, 2)).tolist()
    bin_item = [-1] * n
    item_bin = [-1] * m
    total_disp = 0
    max_disp = 0
    for i in range(m):
        # BFS over bins: bin -> (prev_bin, item moved into prev_bin)
        prev = {}
        q = deque()
        for b in choices[i]:
            if b not in prev:
                prev[b] = (None, i)
                q.append(b)
        target = None
        while q:
            b = q.popleft()
            occ = bin_item[b]
            if occ < 0:
                target = b
                break
            for b2 in choices[occ]:
                if b2 not in prev:
                    prev[b2] = (b, occ)
                    q.append(b2)
        if target is None:
            return total_disp / max(i, 1), max_disp, False
        # walk back, counting displaced items (all but item i itself)
        disp = 0
        b = target
        while b is not None:
            pb, item = prev[b]
            bin_item[b] = item
            item_bin[item] = b
            if item != i:
                disp += 1
            b = pb
        total_disp += disp
        max_disp = max(max_disp, disp)
    return total_disp / m, max_disp, True


def run_displacement(n, alpha, trials, seed):
    rng = np.random.default_rng(seed)
    means, maxs, succ = [], [], []
    for _ in range(trials):
        mean_d, max_d, ok = displacement_trial(n, alpha, rng)
        means.append(mean_d)
        maxs.append(max_d)
        succ.append(1.0 if ok else 0.0)
    out = dict(kind="displacement", n=n, alpha=alpha, trials=trials,
               mean_disp=float(np.mean(means)),
               mean_disp_se=float(np.std(means, ddof=1) / np.sqrt(trials)),
               max_disp_median=float(np.median(maxs)),
               max_disp_mean=float(np.mean(maxs)),
               success_rate=float(np.mean(succ)))
    print(out, flush=True)
    return out


if __name__ == "__main__":
    smoke = len(sys.argv) > 1 and sys.argv[1] == "smoke"
    if smoke:
        run_two_choice(200, 0.5, 20, seed=1)
        run_d_choice(200, 0.9, 3, 10, seed=2)
        run_displacement(200, 0.45, 10, seed=3)
    else:
        for j, alpha in enumerate([0.35, 0.40, 0.45, 0.475, 0.50, 0.525,
                                   0.55, 0.60]):
            run_two_choice(2000, alpha, 600, seed=229001 + j)
        run_two_choice(2000, 0.50, 200, seed=229101)  # second seed
        for j, alpha in enumerate([0.80, 0.90, 0.95]):
            run_d_choice(1000, alpha, 3, 200, seed=229201 + j)
        run_displacement(1000, 0.30, 300, seed=229301)
        run_displacement(1000, 0.45, 300, seed=229302)
