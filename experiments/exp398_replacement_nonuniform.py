#!/usr/bin/env python3
"""exp398: replacement selection under non-uniform keys
(Uncertainty397, follow-up to exp395).

exp395 (uniform): mid run length 1.999M, frozen time-average 0.333.
Continuous iid keys: the CDF transform makes order statistics
identical in distribution to uniform, so run length 2M and frozen
1/3 should be invariant even for exponential / lognormal(sigma=2)
keys -- only ranks matter.  Discrete alphabet of q values: ties are
not frozen (new >= last stays active), pilot M=200 gave run/M
4.01 (q=2), 3.00 (q=3), 2.50 (q=5), 2.22 (q=10), 2.02 (q=100),
i.e. 2q/(q-1) M.  Frozen phase (uniform): F(t)/M ~ (t/2M)^2
(pilot bins 0.063/0.201/0.420/0.719/0.890 at phase centres
0.25/0.45/0.65/0.85/0.95), whose time average is 1/3.
Alternative mechanism: tail weight matters directly, so lognormal
runs deviate from 2M; or ties are a 1/q correction only, giving
run/M ~ 2 + 1/q (q=2: 2.5, not 4).
Centre check: M, N, reps explicit; run length mean AND median
(heavy-tail check), frozen time-average, phase bins, rep_sd.
"""
import heapq
import os
import random
from statistics import mean, median, pstdev

SCALE = float(os.environ.get("SCALE", "1"))


def run_stats(keys, m):
    """Replacement selection over a key list. Returns mid-run lengths,
    frozen time-average/M per mid run, and frozen phase bins
    (phase = outputs into run / (2M), 10 bins, mid runs only)."""
    heap = [(keys[i], i) for i in range(min(m, len(keys)))]
    heapq.heapify(heap)
    idx = len(heap)
    seq = idx
    lengths, frozen_avg = [], []
    phase = [[] for _ in range(10)]
    run_idx = 0
    while heap:
        frozen = []
        run_len = 0
        fsum = 0
        while heap:
            key, _ = heapq.heappop(heap)
            run_len += 1
            if idx < len(keys):
                nk = keys[idx]
                idx += 1
                seq += 1
                if nk >= key:
                    heapq.heappush(heap, (nk, seq))
                else:
                    frozen.append((nk, seq))
            fsum += len(frozen)
            if run_idx >= 1:
                b = min(9, int(run_len / (2 * m) * 10))
                phase[b].append(len(frozen) / m)
        lengths.append(run_len)
        frozen_avg.append(fsum / run_len / m)
        heap = frozen
        heapq.heapify(heap)
        run_idx += 1
    return lengths, frozen_avg, phase


def condition(name, gen, m, n, reps, seed0):
    mid, favg = [], []
    phase = [[] for _ in range(10)]
    for r in range(reps):
        rng = random.Random(seed0 + r)
        keys = [gen(rng) for _ in range(n)]
        lengths, fa, ph = run_stats(keys, m)
        mid += lengths[1:-1]
        favg += fa[1:-1]
        for b in range(10):
            phase[b] += ph[b]
    print(f"{name} run/M mean={mean(mid)/m:.4f} "
          f"median={median(mid)/m:.4f} sd/M={pstdev(mid)/m:.4f} "
          f"nruns={len(mid)} frozen_avg/M={mean(favg):.4f} "
          f"phase={[round(mean(p),3) if p else None for p in phase]}",
          flush=True)
    return mid, favg, phase


def main():
    m = 1000
    n = max(20000, int(400000 * SCALE))
    reps = 5
    condition("uniform", lambda r: r.random(), m, n, reps, 39800)
    condition("exponential", lambda r: r.expovariate(1.0), m, n, reps, 39900)
    condition("lognormal2", lambda r: r.lognormvariate(0, 2), m, n, reps, 40000)
    for q in (2, 3, 5, 10, 100):
        condition(f"discrete q={q} formula={2*q/(q-1):.4f}",
                  lambda r, q=q: r.randrange(q), m, n, reps, 40100 + q)


if __name__ == "__main__":
    main()
