#!/usr/bin/env python3
"""exp402 (follow-up, Uncertainty401): corrected SRPT mean-response formula.

exp399's centre used E[T(x)] = lam*E[min(S,x)^2]/(2(1-rho(x))^2)
+ x/(1-rho(x)) and missed both ways (exponential sim 2.360 vs centre
2.965; mixture sim 2.860 vs centre 1.459).  Diagnosis to test:
  (a) residence term is integral型: int_0^x dr/(1-rho(r)), because the
      relevant load shrinks with remaining size r.  Corrected formula
      gives exponential overall 2.353, bin[4,6] 23.73, bin[0,0.5] 0.2575.
      Alternatives: old x/(1-rho(x)) -> 2.965; waiting denominator to
      first power -> 1.799.
  (b) atoms queue among themselves: two-point mixture huge jobs see an
      effective wall-clock service Sw = a + (b-a)/(1-la*a) = 98.05 with
      utilisation lb*Sw = 0.784, PK waiting 178.4, T_huge = 276.5,
      overall 2.858 (rho=0.5: 1.479).  Small: T_a = 0.0944.
Robustness: uniform[0,2] service (corrected formula centre 2.610) and
deterministic service (single atom = FCFS M/D/1, T = 3.0).
Simulation: event-driven SRPT (tie FIFO) as in exp399, warmup 25% by
arrival order, mean response with seed sd; conditional means by size
bin for exponential.  Analytic centres by numeric integration in-script.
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
    n = len(arr)
    resp = [0.0] * n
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
            running = [rem, now, seq, idx]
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
        elif dist == "uniform":
            svc.append(2.0 * rng.random())
        else:
            svc.append(1.0)
    return arr, svc


def integ(f, a, b, nseg=800):
    if b <= a:
        return 0.0
    h = (b - a) / nseg
    s = 0.0
    for i in range(nseg + 1):
        x = a + i * h
        w = 1 if i in (0, nseg) else (4 if i % 2 else 2)
        s += w * f(x)
    return s * h / 3


def analytic_exp(lam=0.8):
    rho = lambda x: lam * (1 - (x + 1) * math.exp(-x))
    emin2 = lambda x: 2 - (2 * x + 2) * math.exp(-x)
    T = lambda x: (lam * emin2(x) / (2 * (1 - rho(x)) ** 2)
                   + integ(lambda r: 1 / (1 - rho(r)), 0, x, 400))
    overall = integ(lambda x: math.exp(-x) * T(x), 0, 25, 500)
    bins = {}
    for a, b in [(0, 0.5), (4, 6)]:
        p = math.exp(-a) - math.exp(-b)
        bins[(a, b)] = integ(lambda x: math.exp(-x) * T(x), a, b, 200) / p
    return overall, bins


def analytic_uniform(lam=0.8):
    rho = lambda x: lam * (x * x / 4 if x < 2 else 1.0)
    emin2 = lambda x: x * x - x ** 3 / 3
    T = lambda x: (lam * emin2(x) / (2 * (1 - rho(x)) ** 2)
                   + integ(lambda r: 1 / (1 - rho(r)), 0, x, 400))
    return integ(lambda x: 0.5 * T(x), 0, 2, 400)


def analytic_mix(lam):
    la, lb = 0.99 * lam, 0.01 * lam
    ta = SL + la * SL * SL / (2 * (1 - la * SL))
    sw = SL + (SH - SL) / (1 - la * SL)
    th = lb * sw * sw / (2 * (1 - lb * sw)) + sw
    return ta, th, 0.99 * ta + 0.01 * th


def run(dist, lam, n, reps, seed0):
    warm = n // 4
    means, medians = [], []
    cond = {"small": [], "huge": [], "bin0_05": [], "bin4_6": []}
    for r in range(reps):
        rng = random.Random(seed0 + r)
        arr, svc = trace(rng, n, lam, dist)
        resp = srpt(arr, svc)
        body = resp[warm:]
        means.append(mean(body))
        medians.append(median(body))
        if dist == "mix":
            cond["small"].append(mean([resp[i] for i in range(warm, n)
                                       if svc[i] == SL]))
            cond["huge"].append(mean([resp[i] for i in range(warm, n)
                                      if svc[i] == SH]))
        if dist == "exp":
            for key, a, b in [("bin0_05", 0, 0.5), ("bin4_6", 4, 6)]:
                vals = [resp[i] for i in range(warm, n) if a <= svc[i] < b]
                cond[key].append(mean(vals))
    print(f"dist={dist} lambda={lam} n={n} reps={reps} "
          f"mean_resp={mean(means):.3f} seed_sd={pstdev(means):.3f} "
          f"median_resp={mean(medians):.3f}")
    for key, vals in cond.items():
        if vals:
            print(f"  cond {key}: mean={mean(vals):.3f} seed_sd={pstdev(vals):.3f}")
    return mean(means)


def main():
    n = int(200000 * SCALE)
    reps = max(2, int(8 * SCALE))
    ov, bins = analytic_exp()
    print(f"analytic exp overall={ov:.3f} bin0-0.5={bins[(0, 0.5)]:.3f} "
          f"bin4-6={bins[(4, 6)]:.3f}")
    print(f"analytic uniform overall={analytic_uniform():.3f}")
    for lam in (0.8, 0.5):
        ta, th, ov_m = analytic_mix(lam)
        print(f"analytic mix lambda={lam} T_small={ta:.4f} T_huge={th:.2f} "
              f"overall={ov_m:.3f}")
    run("exp", 0.8, n, reps, 40200)
    run("mix", 0.8, n, reps, 40210)
    run("mix", 0.5, n, reps, 40220)
    run("uniform", 0.8, n, reps, 40230)
    run("det", 0.8, n, reps, 40240)


if __name__ == "__main__":
    main()
