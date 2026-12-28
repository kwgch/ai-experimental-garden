#!/usr/bin/env python3
"""exp395: replacement selection run lengths -- 2M mean, sqrt(M) spread?

External merge sort run generation with a heap of size M: output the
smallest active key, read the next input key; if it is >= the last
output it joins the current run, else it is frozen for the next run.
Snowplow argument (Knuth): random input gives mean run length 2M,
vs M for naive chunk sorting.  Questions: how concentrated is the
run length (exponential/memoryless alternative would give sd = mean),
how short is the first run (non-stationary heap), what is the mean
frozen fraction, and how much do near-sorted inputs (Gaussian noise,
block shuffle) lengthen runs -- is displacement < M fully absorbed?

Centre check (script-verified before recording predictions, pilot
M=100/1000): mean mid-run/M = 2.00, sd/M = 0.093 at M=100 and 0.028
at M=1000 (ratio ~ sqrt(10), so sd ~ 0.9*sqrt(M)); first run
1.43-1.72 M; sorted = 1 run; reverse = runs of exactly M;
block shuffle B=M gave 1 run, B=10M gave 2.08M mean.
Centre check: M, N, reps explicit; run lengths reported as mean /
median / sd / quantiles over mid runs (first and last excluded from
the steady-state statistics); frozen fraction sampled uniformly
over outputs in the steady region.
"""
import heapq
import os
import random
from statistics import mean, median, pstdev

SCALE = float(os.environ.get("SCALE", "1"))


def run_lengths(keys, m, sample_frozen=False):
    """Replacement selection. Returns (run lengths, frozen samples).

    Frozen samples: fraction of heap entries tagged for the next run,
    tracked incrementally and sampled every 101 outputs after the
    first run has ended (a sampling period near the run length would
    alias the within-run phase; smoke test caught this).
    """
    heap = []
    it = iter(keys)
    for _ in range(m):
        try:
            k = next(it)
        except StopIteration:
            break
        heapq.heappush(heap, (0, k))
    cur = 0
    lengths = []
    cur_len = 0
    out_count = 0
    frozen = []
    frozen_count = 0
    exhausted = False
    while heap:
        r, k = heapq.heappop(heap)
        if r != cur:
            lengths.append(cur_len)
            cur = r
            cur_len = 0
            frozen_count = 0  # everything left was tagged for this run
        cur_len += 1
        out_count += 1
        if not exhausted:
            try:
                nk = next(it)
            except StopIteration:
                exhausted = True
            else:
                if nk >= k:
                    heapq.heappush(heap, (cur, nk))
                else:
                    heapq.heappush(heap, (cur + 1, nk))
                    frozen_count += 1
        if sample_frozen and cur >= 1 and out_count % 101 == 0 and heap:
            frozen.append(frozen_count / m)
    lengths.append(cur_len)
    return lengths, frozen


def summarise(label, all_lengths, m, frozen_all=()):
    firsts = [L[0] / m for L in all_lengths]
    mids = [x / m for L in all_lengths for x in L[1:-1]]
    nruns = [len(L) for L in all_lengths]
    qs = sorted(mids)
    def q(p):
        return qs[min(len(qs) - 1, int(p * len(qs)))] if qs else float("nan")
    print(f"{label} M={m} reps={len(all_lengths)} nruns={mean(nruns):.1f} "
          f"first/M={mean(firsts):.3f}(sd{pstdev(firsts):.3f}) "
          f"mid_mean/M={mean(mids):.4f} mid_med/M={median(mids):.4f} "
          f"mid_sd/M={pstdev(mids):.4f} q10={q(0.1):.3f} q90={q(0.9):.3f} "
          f"min={qs[0]:.3f} max={qs[-1]:.3f}", flush=True)
    if frozen_all:
        print(f"{label} frozen_frac={mean(frozen_all):.4f}"
              f"(sd{pstdev(frozen_all):.4f} nsamp{len(frozen_all)})",
              flush=True)
    return mids


def main():
    big = SCALE >= 0.5
    m, n, reps = (1000, 400000, 5) if big else (200, 40000, 2)
    all_L, frozen = [], []
    for rep in range(reps):
        rng = random.Random(395000 + rep)
        L, fr = run_lengths([rng.random() for _ in range(n)], m,
                            sample_frozen=True)
        assert sum(L) == n
        all_L.append(L)
        frozen += fr
    summarise("random", all_L, m, frozen)

    # known cases (deterministic)
    n2 = 50000 if big else 10000
    L, _ = run_lengths([i / n2 for i in range(n2)], m)
    print(f"sorted runs={len(L)} lengths={L[:3]}", flush=True)
    L, _ = run_lengths([1 - i / n2 for i in range(n2)], m)
    print(f"reverse runs={len(L)} first_lengths={L[:3]} "
          f"all_M={all(x == m for x in L[:-1])}", flush=True)

    # near-sorted: Gaussian noise on sorted keys
    all_L = []
    for rep in range(reps):
        rng = random.Random(395100 + rep)
        keys = [i / n2 + rng.gauss(0, 0.01) for i in range(n2)]
        L, _ = run_lengths(keys, m)
        assert sum(L) == n2
        all_L.append(L)
    print(f"noisy sigma0.01 N={n2} runs={mean([len(L) for L in all_L]):.1f} "
          f"mean_len/M={mean([mean(L) / m for L in all_L]):.3f} "
          f"first/M={mean([L[0] / m for L in all_L]):.3f}", flush=True)

    # block shuffle: displacement bounded by B
    for b in (m, 10 * m):
        all_L = []
        for rep in range(reps):
            rng = random.Random(395200 + rep)
            keys = list(range(n2))
            for i in range(0, n2, b):
                chunk = keys[i:i + b]
                rng.shuffle(chunk)
                keys[i:i + b] = chunk
            L, _ = run_lengths(keys, m)
            assert sum(L) == n2
            all_L.append(L)
        print(f"blockshuffle B={b} runs={mean([len(L) for L in all_L]):.2f} "
              f"mean_len/M={mean([mean(L) / m for L in all_L]):.3f}",
              flush=True)

    # robustness: M=100, sd scaling
    m3, n3 = (100, 100000) if big else (50, 20000)
    all_L = []
    for rep in range(reps):
        rng = random.Random(395300 + rep)
        L, _ = run_lengths([rng.random() for _ in range(n3)], m3)
        assert sum(L) == n3
        all_L.append(L)
    summarise("random_smallM", all_L, m3)


if __name__ == "__main__":
    main()
