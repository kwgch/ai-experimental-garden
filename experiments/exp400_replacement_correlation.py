#!/usr/bin/env python3
"""exp400: discrete frozen-rate closed form + correlation invariance
of replacement selection (Uncertainty400, follow-up to exp398).

exp398: discrete alphabet q gives run/M = 2q/(q-1) and frozen
time-averages q2 0.2493, q3 0.2773, q5 0.2997, q10 0.3163,
q100 0.3315.  Deficit from 1/3 is ~1/(6q) in every case, i.e.
candidate closed form frozen_avg = (2q-1)/(6q): q2 0.25, q3 0.2778,
q6 0.3056, q20 0.325, q100 0.3317.  Measured values sit ~0.0005
below the candidate at M=1000; test M=250 vs 4000 for a finite-M
deficit.  Phase curve f(u), u = outputs / expected run length,
recorded in 10 bins for q=2 and q=6 (continuous case f=u^2).

Correlation: pilot (M=200) AR(1) phi in {-0.5,0,0.5,0.9,0.99} all
gave mean run/M ~2.0 and frozen ~0.333.  Snowplow argument suggests
mean run length 2M for any stationary continuous input -- correlation
should move only the distribution shape (median, sd), not the mean.
Alternative: positive correlation creates locally sorted stretches
and mean run/M deviates strongly at phi=0.99; regime-switching
(mean jumps every 5000 keys) breaks it via non-stationarity.
Centre check: M, N, reps explicit; run mean AND median AND sd,
frozen time-average, seed sd.  Mid runs only (first/last excluded).
"""
import heapq
import math
import os
import random
from statistics import mean, median, pstdev

SCALE = float(os.environ.get("SCALE", "1"))


def run_stats(keys, m, expected_run=None):
    """Returns (mid run lengths, frozen time-avg per mid run,
    phase bins of frozen fraction vs u=outputs/expected_run)."""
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
            if run_idx >= 1 and expected_run:
                b = min(9, int(run_len / expected_run * 10))
                phase[b].append(len(frozen) / m)
        lengths.append(run_len)
        frozen_avg.append(fsum / run_len / m)
        heap = frozen
        heapq.heapify(heap)
        run_idx += 1
    return lengths[1:-1], frozen_avg[1:-1], phase


def discrete_keys(rng, n, q):
    return [rng.randrange(q) for _ in range(n)]


def ar1_keys(rng, n, phi):
    sd = math.sqrt(1 - phi * phi)
    x, out = 0.0, []
    for _ in range(n):
        x = phi * x + rng.gauss(0, sd)
        out.append(x)
    return out


def regime_keys(rng, n, block=5000):
    out = []
    while len(out) < n:
        mu = rng.gauss(0, 2.0)
        out.extend(mu + rng.gauss(0, 1.0) for _ in range(block))
    return out[:n]


def summarise(label, gen, m, n, reps, seed0, expected_run=None):
    run_means, run_meds, run_sds, favgs = [], [], [], []
    phase_all = [[] for _ in range(10)]
    for r in range(reps):
        rng = random.Random(seed0 + r)
        keys = gen(rng, n)
        L, fa, ph = run_stats(keys, m, expected_run)
        run_means.append(mean(L) / m)
        run_meds.append(median(L) / m)
        run_sds.append(pstdev(L) / m)
        favgs.append(mean(fa))
        for b in range(10):
            if ph[b]:
                phase_all[b].append(mean(ph[b]))
    print(f"{label}: M={m} N={n} reps={reps} run/M mean={mean(run_means):.4f} "
          f"seed_sd={pstdev(run_means):.4f} median={mean(run_meds):.4f} "
          f"run_sd/M={mean(run_sds):.4f} frozen_avg={mean(favgs):.4f} "
          f"frozen_seed_sd={pstdev(favgs):.4f}")
    if expected_run:
        print("  phase f(u): " + " ".join(
            f"{mean(phase_all[b]):.3f}" if phase_all[b] else "  -  "
            for b in range(10)))


def main():
    # discrete frozen closed form
    for q in (2, 3, 6, 20, 100):
        m = int(1000 * SCALE) or 100
        summarise(f"discrete q={q} cand={(2*q-1)/(6*q):.4f}",
                  lambda rng, n, q=q: discrete_keys(rng, n, q),
                  m=m, n=int(400000 * SCALE) or 40000,
                  reps=max(2, int(6 * SCALE)), seed0=40000 + q,
                  expected_run=2 * q / (q - 1) * m if q in (2, 6) else None)
    # finite-M deficit at q=2
    for m in (250, 4000):
        mm = int(m * SCALE) or 50
        summarise(f"discrete q=2 finiteM",
                  lambda rng, n: discrete_keys(rng, n, 2),
                  m=mm, n=int(400 * mm * SCALE) or 20000,
                  reps=max(2, int(6 * SCALE)), seed0=40100 + m)
    # correlation invariance
    m = int(500 * SCALE) or 100
    n = int(300000 * SCALE) or 30000
    reps = max(2, int(6 * SCALE))
    for phi in (-0.9, 0.0, 0.9, 0.99):
        summarise(f"AR1 phi={phi}", lambda rng, nn, phi=phi: ar1_keys(rng, nn, phi),
                  m=m, n=n, reps=reps, seed0=40200 + int((phi + 1) * 100))
    summarise("regime-switch", lambda rng, nn: regime_keys(rng, nn),
              m=m, n=n, reps=reps, seed0=40300)


if __name__ == "__main__":
    main()
