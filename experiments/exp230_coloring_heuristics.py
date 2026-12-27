"""exp230: can ordering heuristics beat the DSATUR floor in greedy colouring?

Follow-up to exp227 (Uncertainty229): random order 126.5, DSATUR 115.4 on
G(1000,1/2), chromatic scale n/(2 log2 n)=50.3. Here, paired on the same
graphs: smallest-last order, iterated greedy (reorder by colour classes,
reverse class order, 50 rounds; structurally non-increasing), and greedy
independent-set extraction (start from max degree, then repeatedly take
the candidate with max degree in the remaining graph). Alternative: all
local orders floor near 115 and only global search approaches optimum.
Robustness: n=2000 extraction.
Centre check: vertex count n, class sizes; colour counts mean/median/sd,
paired differences on identical graphs to remove graph noise.
"""
import heapq
import sys

import numpy as np


def adjacency_masks(n, p, rng):
    a = rng.random((n, n)) < p
    a = np.triu(a, 1)
    a = a | a.T
    packed = np.packbits(a, axis=1, bitorder="little")
    masks = [int.from_bytes(row.tobytes(), "little") for row in packed]
    return masks, a.sum(axis=1), a


def first_fit_colours(masks, order):
    class_adj = []
    colour = {}
    for v in order:
        v = int(v)
        bit = 1 << v
        for c in range(len(class_adj)):
            if not class_adj[c] & bit:
                class_adj[c] |= masks[v]
                colour[v] = c
                break
        else:
            class_adj.append(masks[v])
            colour[v] = len(class_adj) - 1
    return len(class_adj), colour


def smallest_last_order(adj, degrees, n):
    deg = degrees.astype(int).copy()
    removed = np.zeros(n, dtype=bool)
    heap = [(int(deg[v]), v) for v in range(n)]
    heapq.heapify(heap)
    removal = []
    while heap:
        d, v = heapq.heappop(heap)
        if removed[v] or d != deg[v]:
            continue
        removed[v] = True
        removal.append(v)
        for u in np.nonzero(adj[v] & ~removed)[0]:
            deg[u] -= 1
            heapq.heappush(heap, (int(deg[u]), int(u)))
    return removal[::-1]  # colour in reverse removal order


def iterated_greedy(masks, order, rounds=50):
    k, colour = first_fit_colours(masks, order)
    history = [k]
    n = len(masks)
    for _ in range(rounds):
        # group by colour class, last class first
        new_order = sorted(range(n), key=lambda v: -colour[v])
        k2, colour2 = first_fit_colours(masks, new_order)
        history.append(k2)
        k, colour = k2, colour2
    return k, history


def independent_set_extraction(masks, degrees, n):
    """Repeatedly extract a greedy independent set: start at the
    max-degree remaining vertex, then take the candidate (non-neighbour
    of the set) with max degree in the remaining graph."""
    remaining = (1 << n) - 1
    classes = []
    while remaining:
        # start vertex: max degree among remaining
        cand = remaining
        cls = []
        while cand:
            # pick candidate with max popcount(masks[v] & remaining)
            best_v, best_score = -1, -1
            c = cand
            while c:
                lsb = c & -c
                v = lsb.bit_length() - 1
                score = (masks[v] & remaining).bit_count()
                if score > best_score:
                    best_v, best_score = v, score
                c ^= lsb
            cls.append(best_v)
            cand &= ~masks[best_v]
            cand &= ~(1 << best_v)
        classes.append(len(cls))
        for v in cls:
            remaining &= ~(1 << v)
    return len(classes), classes


def run(n, trials, seed, extraction=True):
    rng = np.random.default_rng(seed)
    rand_k, sl_k, ig_k, ex_k, ex_first = [], [], [], [], []
    monotone_ok = 0
    for t in range(trials):
        masks, degrees, adj = adjacency_masks(n, 0.5, rng)
        order = rng.permutation(n)
        k_rand, _ = first_fit_colours(masks, order)
        rand_k.append(k_rand)
        k_sl, _ = first_fit_colours(
            masks, smallest_last_order(adj, degrees, n))
        sl_k.append(k_sl)
        k_ig, hist = iterated_greedy(masks, order)
        ig_k.append(k_ig)
        if all(hist[i + 1] <= hist[i] for i in range(len(hist) - 1)):
            monotone_ok += 1
        if extraction:
            k_ex, classes = independent_set_extraction(masks, degrees, n)
            ex_k.append(k_ex)
            ex_first.append(classes[0])
        print(f"  n={n} trial {t + 1}/{trials} rand={k_rand} sl={k_sl} "
              f"ig={k_ig}" + (f" ex={ex_k[-1]}" if extraction else ""),
              flush=True)

    def stats(x):
        x = np.array(x, dtype=float)
        return dict(mean=float(x.mean()),
                    se=float(x.std(ddof=1) / np.sqrt(len(x))),
                    median=float(np.median(x)), sd=float(x.std(ddof=1)))

    out = dict(n=n, trials=trials, random=stats(rand_k),
               smallest_last=stats(sl_k), iterated=stats(ig_k),
               iterated_improvement=float(np.mean(rand_k) - np.mean(ig_k)),
               monotone_trials=monotone_ok)
    if extraction:
        out["extraction"] = stats(ex_k)
        out["extraction_first_class"] = float(np.mean(ex_first))
        out["scale_n_over_2log2n"] = n / (2 * np.log2(n))
        out["extraction_ratio"] = float(np.mean(ex_k)) / out[
            "scale_n_over_2log2n"]
    print(out, flush=True)
    return out


if __name__ == "__main__":
    smoke = len(sys.argv) > 1 and sys.argv[1] == "smoke"
    if smoke:
        run(200, 3, seed=1)
    else:
        run(1000, 60, seed=230001)
        run(1000, 20, seed=230002)   # second seed
        run(2000, 20, seed=230003)
