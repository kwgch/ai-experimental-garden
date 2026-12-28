#!/usr/bin/env python3
"""exp399: FCFS vs processor-sharing vs SRPT under size skew.

Service mean 1, rho=0.8 (lambda=0.8).  Two-point mixture: 99% size
0.0909, 1% size 91 (E[S^2]=82.8).  Analytic centres (script-checked
before recording predictions, Evolution 13):
  FCFS mixture mean response = 1 + lam E[S^2]/(2(1-rho)) = 166.6
  PS   mean response = E[S]/(1-rho) = 5 for ANY distribution
       (conditional: small 0.455, huge 455)
  SRPT (Schrage): small 0.094, huge 136.5, overall 1.459
  exponential service: FCFS = PS = 5, SRPT = 2.965 (numeric integral)
  deterministic: FCFS = SRPT(tie FIFO) = 3, PS = 5 (PS worst)
Alternative mechanisms: PS suffers the same head-of-line blocking as
FCFS (mixture mean >> 5); or SRPT starves huge jobs so its overall
mean exceeds PS.  Robustness: rho=0.5 (FCFS 42.4, PS 2, SRPT 1.272).
Centre check: lambda, sizes, n, reps explicit; mean AND median
response (mixture mean is huge-job dominated), seed sd of the mean.
Common random numbers: same arrival/service trace for all policies.
First 25% of jobs by arrival order are warmup, excluded from stats
(mixture relaxation is slow: at n=4000 the PS mean read 2.6 vs the
steady-state 5, a finite-horizon transient, not a policy effect).
"""
import heapq
import os
import random
from statistics import mean, median, pstdev

SCALE = float(os.environ.get("SCALE", "1"))
SL = 0.09 / 0.99
SH = 91.0


def fcfs(arr, svc):
    resp = []
    free = 0.0
    for a, s in zip(arr, svc):
        start = max(a, free)
        free = start + s
        resp.append(free - a)
    return resp


def srpt(arr, svc):
    """Preemptive shortest-remaining-processing-time, tie FIFO."""
    n = len(arr)
    resp = [0.0] * n
    heap = []  # (remaining, seq, idx)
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
                    running = [rem, now, seq, idx]
                continue
            # arrival preempts maybe
            now = next_arr
            rem_now = running[0] - (now - running[1])
            heapq.heappush(heap, (rem_now, running[2], running[3]))
            running = None
        else:
            now = next_arr
        # add all arrivals up to now
        while i < n and arr[i] <= now:
            heapq.heappush(heap, (svc[i], i, i))
            i += 1
        if heap:
            rem, seq, idx = heapq.heappop(heap)
            running = [rem, now, seq, idx]
    return resp


def ps(arr, svc):
    """Processor sharing via virtual time: V advances at rate 1/k
    with k active jobs; a job arriving at virtual time V_a with size
    s departs when V reaches V_a + s.  Departures are a heap on tags,
    O(log n) per event (the naive active-list update is too slow when
    a huge job keeps hundreds of small jobs co-resident)."""
    n = len(arr)
    resp = [0.0] * n
    heap = []  # (tag, idx)
    i = 0
    now = 0.0
    virt = 0.0
    while i < n or heap:
        next_arr = arr[i] if i < n else float("inf")
        if heap:
            k = len(heap)
            finish = now + (heap[0][0] - virt) * k
            if finish <= next_arr:
                virt = heap[0][0]
                now = finish
                while heap and heap[0][0] <= virt + 1e-12:
                    _, idx = heapq.heappop(heap)
                    resp[idx] = now - arr[idx]
                continue
            virt += (next_arr - now) / k
            now = next_arr
        else:
            now = next_arr
        while i < n and arr[i] <= now:
            heapq.heappush(heap, (virt + svc[i], i))
            i += 1
    return resp


def trace(rng, n, lam, dist):
    arr, svc = [], []
    t = 0.0
    for _ in range(n):
        t += rng.expovariate(lam)
        arr.append(t)
        if dist == "mix":
            svc.append(SH if rng.random() < 0.01 else SL)
        elif dist == "exp":
            svc.append(rng.expovariate(1.0))
        else:
            svc.append(1.0)
    return arr, svc


def run_condition(dist, lam, n, reps, seed0):
    out = {p: {"mean": [], "median": []} for p in ("fcfs", "ps", "srpt")}
    warm = n // 4
    for r in range(reps):
        rng = random.Random(seed0 + r)
        arr, svc = trace(rng, n, lam, dist)
        for name, fn in (("fcfs", fcfs), ("ps", ps), ("srpt", srpt)):
            resp = fn(arr, svc)[warm:]
            out[name]["mean"].append(mean(resp))
            out[name]["median"].append(median(resp))
    return out


def main():
    n = int(120000 * SCALE)
    reps = max(2, int(6 * SCALE))
    for dist, lam in (("mix", 0.8), ("exp", 0.8), ("det", 0.8), ("mix", 0.5)):
        out = run_condition(dist, lam, n, reps, seed0=39900)
        print(f"dist={dist} lambda={lam} n={n} reps={reps}")
        for name in ("fcfs", "ps", "srpt"):
            m, md = out[name]["mean"], out[name]["median"]
            print(f"  {name}: mean_resp={mean(m):.3f} seed_sd={pstdev(m):.3f} "
                  f"median_resp={mean(md):.3f} median_seed_sd={pstdev(md):.3f}")


if __name__ == "__main__":
    main()
