"""exp272 (follow-up of exp269 / Uncertainty271): Boruvka component-count
ratios per phase on the complete graph with iid weights.

Each merged super-component contains exactly one mutual-best pair of
components, so next component count = number of mutual pairs in the
component choice graph. Question: do ratios stay ~0.21 across phases,
and what is the log-n coefficient of the phase count?
Robustness: monotone weight transform U^2 (identical trace) and
Euclidean points in the unit square (spatial locality).
"""
import sys
import numpy as np


def boruvka_trace(w):
    """w symmetric, inf diagonal. Returns counts, mutual counts, sizes."""
    n = w.shape[0]
    comp = np.arange(n)
    counts, mutuals, giant, weighted_ratio = [], [], [], []
    while True:
        ncomp = int(comp.max()) + 1
        if ncomp == 1:
            break
        same = comp[:, None] == comp[None, :]
        masked = np.where(same, np.inf, w)
        partner = np.argmin(masked, axis=1)
        best_w = masked[np.arange(n), partner]
        # one chosen edge per component: minimum outgoing
        choice = {}
        for i in range(n):
            c = int(comp[i])
            if c not in choice or best_w[i] < choice[c][0]:
                choice[c] = (float(best_w[i]), i, int(partner[i]))
        dest = {c: int(comp[j]) for c, (_, i, j) in choice.items()}
        mutual = sum(1 for c, d in dest.items() if dest.get(d) == c and d > c)
        mutuals.append(mutual)
        parent = list(range(ncomp))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for c, d in dest.items():
            rc, rd = find(c), find(d)
            if rc != rd:
                parent[rc] = rd
        roots = np.array([find(int(c)) for c in comp])
        _, comp = np.unique(roots, return_inverse=True)
        sizes = np.bincount(comp).astype(np.float64)
        counts.append(int(len(sizes)))
        giant.append(float(sizes.max()) / n)
        weighted_ratio.append(float((sizes ** 2).sum() / n) / float(sizes.mean()))
    return {"phases": len(counts), "counts": counts, "mutuals": mutuals,
            "giant": giant, "weighted_ratio": weighted_ratio}


def complete_weights(rng, n):
    w = rng.random((n, n), dtype=np.float32)
    w = np.triu(w, 1)
    w = w + w.T
    np.fill_diagonal(w, np.inf)
    return w


def run_complete(n, trials, seed):
    rng = np.random.default_rng(seed)
    phases, ratios, giant2, wr2 = [], [[], [], [], []], [], []
    mutual_ok = 0
    total_phases_checked = 0
    for _ in range(trials):
        r = boruvka_trace(complete_weights(rng, n))
        phases.append(r["phases"])
        prev = n
        for k, c in enumerate(r["counts"]):
            if k < 4:
                ratios[k].append(c / prev)
            prev = c
        if len(r["counts"]) >= 2:
            giant2.append(r["giant"][1])
            wr2.append(r["weighted_ratio"][1])
        total_phases_checked += len(r["counts"])
        mutual_ok += sum(1 for c, m in zip(r["counts"], r["mutuals"]) if c == m)
    out = {"n": n, "trials": trials,
           "phases_mean": float(np.mean(phases)),
           "phases_median": float(np.median(phases)),
           "phases_se": float(np.std(phases) / np.sqrt(trials)),
           "mutual_equals_count_frac": mutual_ok / total_phases_checked}
    for k in range(4):
        if ratios[k]:
            out[f"r{k+1}_mean"] = float(np.mean(ratios[k]))
            out[f"r{k+1}_se"] = float(np.std(ratios[k]) / np.sqrt(len(ratios[k])))
            out[f"r{k+1}_trials"] = len(ratios[k])
    if giant2:
        out["giant2_mean"] = float(np.mean(giant2))
        out["weighted_ratio2_mean"] = float(np.mean(wr2))
    return out


def run_euclidean(n, trials, seed):
    rng = np.random.default_rng(seed)
    phases = []
    for _ in range(trials):
        pts = rng.random((n, 2)).astype(np.float32)
        d2 = ((pts[:, None, :] - pts[None, :, :]) ** 2).sum(axis=2)
        np.fill_diagonal(d2, np.inf)
        phases.append(boruvka_trace(d2)["phases"])
    return {"n": n, "trials": trials, "phases_mean": float(np.mean(phases)),
            "phases_median": float(np.median(phases)),
            "phases_se": float(np.std(phases) / np.sqrt(trials))}


def main():
    smoke = "--smoke" in sys.argv
    if smoke:
        print("smoke complete", run_complete(200, 5, 1))
        print("smoke euclidean", run_euclidean(200, 3, 1))
        rng = np.random.default_rng(3)
        w = complete_weights(rng, 100)
        print("smoke monotone identical",
              boruvka_trace(w)["counts"] == boruvka_trace(w ** 2)["counts"])
        return
    print("complete n=500", run_complete(500, 200, 272), flush=True)
    print("complete n=2000", run_complete(2000, 100, 272), flush=True)
    print("complete n=2000 alt-seed", run_complete(2000, 100, 1272), flush=True)
    print("complete n=8000", run_complete(8000, 12, 272), flush=True)
    print("euclidean n=2000", run_euclidean(2000, 30, 272), flush=True)
    rng = np.random.default_rng(2272)
    ident = all(boruvka_trace(w := complete_weights(rng, 300))["counts"]
                == boruvka_trace(w ** 2)["counts"] for _ in range(5))
    print("monotone U^2 identical (5 trials n=300):", ident)


if __name__ == "__main__":
    main()
