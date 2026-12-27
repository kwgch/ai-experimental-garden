"""exp269: Boruvka phases on complete graph with iid edge weights.

Each phase every component selects its minimum outgoing edge and merges.
Phase 1 components each contain exactly one mutual nearest-neighbour pair,
so component count = mutual pair count, expectation C(n,2)/(2n-3) ~ n/4.
Question: phase count ~ log_4 n (quartering) vs log_2 n (halving guarantee)
vs ~3 (random-mapping giant). Robustness: cycle graph.
"""
import sys
import numpy as np


def boruvka_complete(w):
    """w: symmetric weight matrix, inf diagonal. Returns dict of traces."""
    n = w.shape[0]
    comp = np.arange(n)
    ncomp = n
    comp_counts = []
    giant_fracs = []
    mst_weight = 0.0
    chosen_edges = set()
    phases = 0
    mutual_pairs_phase1 = None
    while ncomp > 1:
        phases += 1
        # nearest neighbour outside own component, per vertex
        same = comp[:, None] == comp[None, :]
        masked = np.where(same, np.inf, w)
        partner = np.argmin(masked, axis=1)
        if phases == 1:
            mutual = sum(1 for i in range(n) if partner[partner[i]] == i and partner[i] > i)
            mutual_pairs_phase1 = mutual
        # union via chosen edges; collect MST edges (dedupe undirected)
        parent = list(range(n))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        # start from current components: union within component first
        first = {}
        for i in range(n):
            c = comp[i]
            if c in first:
                ri, rj = find(i), find(first[c])
                if ri != rj:
                    parent[ri] = rj
            else:
                first[c] = i
        # ONE chosen edge per component: its minimum outgoing edge
        best_w = masked[np.arange(n), partner]
        comp_best = {}
        for i in range(n):
            c = int(comp[i])
            if c not in comp_best or best_w[i] < comp_best[c][0]:
                comp_best[c] = (float(best_w[i]), i, int(partner[i]))
        for c, (bw, i, j) in comp_best.items():
            a, b = (i, j) if i < j else (j, i)
            if (a, b) not in chosen_edges:
                # Boruvka chosen edges (distinct weights) form a forest and
                # lie in the MST; verified against Kruskal in tests.
                chosen_edges.add((a, b))
                mst_weight += float(w[a, b])
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[ri] = rj
        roots = np.array([find(i) for i in range(n)])
        _, comp = np.unique(roots, return_inverse=True)
        ncomp = int(comp.max()) + 1
        comp_counts.append(ncomp)
        sizes = np.bincount(comp)
        giant_fracs.append(float(sizes.max()) / n)
    return {
        "phases": phases,
        "comp_counts": comp_counts,
        "giant_fracs": giant_fracs,
        "mst_weight": mst_weight,
        "mst_edges": len(chosen_edges),
        "mutual_pairs_phase1": mutual_pairs_phase1,
    }


def boruvka_cycle(weights):
    """weights[i] = weight of edge i -- (i+1) % n. Returns phase count."""
    n = len(weights)
    comp = list(range(n))
    ncomp = n
    phases = 0
    while ncomp > 1:
        phases += 1
        # each component: min boundary edge (edge i is boundary if comp differ)
        best = {}
        for i in range(n):
            j = (i + 1) % n
            if comp[i] != comp[j]:
                for c in (comp[i], comp[j]):
                    if c not in best or weights[i] < best[c][0]:
                        best[c] = (weights[i], i)
        parent = list(range(n))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        first = {}
        for i in range(n):
            c = comp[i]
            if c in first:
                ri, rj = find(i), find(first[c])
                if ri != rj:
                    parent[ri] = rj
            else:
                first[c] = i
        for c, (_, i) in best.items():
            j = (i + 1) % n
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[ri] = rj
        roots = [find(i) for i in range(n)]
        uniq = {r: k for k, r in enumerate(sorted(set(roots)))}
        comp = [uniq[r] for r in roots]
        ncomp = len(uniq)
    return phases


def run_complete(n, trials, seed):
    rng = np.random.default_rng(seed)
    phases, c1, c2ratio, giant1, mst = [], [], [], [], []
    mutual_ok = 0
    for _ in range(trials):
        w = rng.random((n, n), dtype=np.float32)
        w = np.triu(w, 1)
        w = w + w.T  # uniform iid pair weights, symmetric
        np.fill_diagonal(w, np.inf)
        r = boruvka_complete(w)
        phases.append(r["phases"])
        c1.append(r["comp_counts"][0])
        if len(r["comp_counts"]) > 1:
            c2ratio.append(r["comp_counts"][1] / r["comp_counts"][0])
        giant1.append(r["giant_fracs"][0])
        mst.append(r["mst_weight"])
        if r["mutual_pairs_phase1"] == r["comp_counts"][0]:
            mutual_ok += 1
    return {
        "n": n, "trials": trials,
        "phases_mean": float(np.mean(phases)), "phases_median": float(np.median(phases)),
        "phases_sd": float(np.std(phases)), "phases_se": float(np.std(phases) / np.sqrt(trials)),
        "c1_mean": float(np.mean(c1)), "c1_ratio": float(np.mean(c1) / n),
        "c1_expected": n * (n - 1) / 2 / (2 * n - 3),
        "c2_ratio_mean": float(np.mean(c2ratio)),
        "giant1_mean": float(np.mean(giant1)), "giant1_median": float(np.median(giant1)),
        "giant1_max": float(np.max(giant1)),
        "mst_mean": float(np.mean(mst)), "mst_se": float(np.std(mst) / np.sqrt(trials)),
        "mutual_equals_c1_frac": mutual_ok / trials,
    }


def run_cycle(n, trials, seed):
    rng = np.random.default_rng(seed)
    phases = [boruvka_cycle(rng.random(n)) for _ in range(trials)]
    return {"n": n, "trials": trials, "phases_mean": float(np.mean(phases)),
            "phases_median": float(np.median(phases)),
            "phases_se": float(np.std(phases) / np.sqrt(trials))}


def main():
    smoke = "--smoke" in sys.argv
    if smoke:
        print("smoke complete", run_complete(200, 5, 1))
        print("smoke cycle", run_cycle(200, 5, 1))
        return
    for n, trials in [(250, 400), (1000, 200), (4000, 40)]:
        print(f"complete n={n}", run_complete(n, trials, 269), flush=True)
    print("complete n=1000 alt-seed", run_complete(1000, 200, 1269), flush=True)
    print("cycle n=1000", run_cycle(1000, 200, 269), flush=True)


if __name__ == "__main__":
    main()
