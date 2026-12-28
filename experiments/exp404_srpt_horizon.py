#!/usr/bin/env python3
"""exp404 (follow-up, Uncertainty404): SRPT atom-queue centre too high --
finite-horizon transient or model error?

exp402: two-point mixture (99% a=0.09/0.99, 1% b=91), rho=0.8, n=200k:
overall 2.674 vs atom-queue centre 2.858 (-6.4%); rho=0.5: 1.443 vs 1.479.
Relaxation estimate: huge-class M/M/1 with Sw=98.05, lb=0.008:
tau = 1/(sqrt(1/Sw)-sqrt(lb))^2 ~ 7400 time units; warmup at n=200k is
62500 time units ~ 8 tau, so transient should already be gone.
Test: n=2M (10x) rho=0.8, second-half window at n=200k, decomposition of
huge response into first-start waiting + wall-clock service Sw, PK waiting
with measured E[Sw^2], rho=0.5 at n=1M. Alternative: finite horizon.
"""
import heapq
import math
import os
import random
from statistics import mean, median, pstdev

SCALE = float(os.environ.get("SCALE", "1"))
SL = 0.09 / 0.99
SH = 91.0


def srpt(arr, svc):
    """Return (response, first_start) per job. Tie FIFO by arrival seq."""
    n = len(arr)
    resp = [0.0] * n
    first_start = [None] * n
    heap = []
    i = 0
    now = 0.0
    running = None  # [remaining_at_start, start_time, seq, idx]
    while i < n or heap or running is not None:
        next_arr = arr[i] if i < n else float("inf")
        if running is not None:
            finish = running[1] + running[0]
            if finish <= next_arr:
                now = finish
                resp[running[3]] = now - arr[running[3]]
                running = None
                if heap:
                    rem, seq, idx = heapq.heappop(heap)
                    if first_start[idx] is None:
                        first_start[idx] = now
                    running = [rem, now, seq, idx]
                continue
            now = next_arr
            rem_now = running[0] - (now - running[1])
            heapq.heappush(heap, (rem_now, running[2], running[3]))
            running = None
        else:
            now = next_arr
        while i < n and arr[i] <= now:
            heapq.heappush(heap, (svc[i], i, i))
            i += 1
        if heap:
            rem, seq, idx = heapq.heappop(heap)
            if first_start[idx] is None:
                first_start[idx] = now
            running = [rem, now, seq, idx]
    return resp, first_start


def run(n, lam, seed):
    rng = random.Random(seed)
    arr, svc = [], []
    t = 0.0
    for _ in range(n):
        t += rng.expovariate(lam)
        arr.append(t)
        svc.append(SH if rng.random() < 0.01 else SL)
    resp, first_start = srpt(arr, svc)
    warm = n // 4
    kept = resp[warm:]
    second_half = resp[n // 2:]
    huge = [i for i in range(warm, n) if svc[i] == SH]
    huge_resp = [resp[i] for i in huge]
    huge_wait = [first_start[i] - arr[i] for i in huge]
    huge_sw = [resp[i] - (first_start[i] - arr[i]) for i in huge]
    return {
        "overall": mean(kept), "median": median(kept),
        "second_half": mean(second_half),
        "huge_resp": mean(huge_resp), "huge_wait": mean(huge_wait),
        "sw_mean": mean(huge_sw),
        "sw2_ratio": mean([x * x for x in huge_sw]) / mean(huge_sw) ** 2,
        "n_huge": len(huge),
    }


def centre(lam):
    la, lb = 0.99 * lam, 0.01 * lam
    ta = SL + la * SL * SL / (2 * (1 - la * SL))
    sw = SL + (SH - SL) / (1 - la * SL)
    wait = lb * sw * sw / (2 * (1 - lb * sw))
    return 0.99 * ta + 0.01 * (wait + sw), wait + sw, sw, wait


def summarise(label, rows, lam):
    ov = [r["overall"] for r in rows]
    c, hc, sw, wait = centre(lam)
    print(f"{label} reps={len(rows)} overall={mean(ov):.4f} seed_sd={pstdev(ov):.4f} "
          f"median={mean([r['median'] for r in rows]):.4f} centre={c:.4f}")
    print(f"{label} second_half={mean([r['second_half'] for r in rows]):.4f} "
          f"huge_resp={mean([r['huge_resp'] for r in rows]):.2f} centre_huge={hc:.2f} "
          f"huge_wait={mean([r['huge_wait'] for r in rows]):.2f} pk_wait_model={wait:.2f}")
    swm = mean([r["sw_mean"] for r in rows])
    ratio = mean([r["sw2_ratio"] for r in rows])
    lb = 0.01 * lam
    pk_measured = lb * ratio * swm ** 2 / (2 * (1 - lb * swm))
    print(f"{label} sw_mean={swm:.3f} centre_sw={sw:.3f} sw2_ratio={ratio:.4f} "
          f"pk_wait_measured={pk_measured:.2f}")


def main():
    n_small = int(200000 * SCALE)
    n_big = int(2000000 * SCALE)
    n_mid = int(1000000 * SCALE)
    reps_small = 8 if SCALE >= 1 else 2
    reps_big = 4 if SCALE >= 1 else 1
    rows = [run(n_small, 0.8, 40400 + s) for s in range(reps_small)]
    summarise(f"rho0.8_n{n_small}", rows, 0.8)
    rows = [run(n_big, 0.8, 40500 + s) for s in range(reps_big)]
    summarise(f"rho0.8_n{n_big}", rows, 0.8)
    rows = [run(n_mid, 0.5, 40600 + s) for s in range(reps_big)]
    summarise(f"rho0.5_n{n_mid}", rows, 0.5)


if __name__ == "__main__":
    main()
