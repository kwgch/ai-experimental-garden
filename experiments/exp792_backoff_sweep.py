#!/usr/bin/env python3
"""exp792 follow-up: backoff threshold p0-dependence, exponential backoff
vs fixed wait, clearing-time (correlated) mechanism, jitter, attempt cost.
"""
import math
import random
import statistics


def mean_T(w, tau, p0=0.8):
    p = p0 * math.exp(-w / tau)
    return 1 + p0 * (w + 1) / (1 - p)


def opt_w(tau, p0=0.8, cost=0.0):
    def obj(w):
        p = p0 * math.exp(-w / tau)
        return mean_T(w, tau, p0) + cost * (1 + p0 / (1 - p))
    ws = [i * 0.01 for i in range(4001)]
    return min(ws, key=obj)


def backoff(w1, base, tau=1.0, p0=0.8):
    surv, t, dist, w = p0, 1.0, [(1.0, 1 - p0)], w1
    for _ in range(80):
        t += w + 1
        p = p0 * math.exp(-w / tau)
        dist.append((t, surv * (1 - p)))
        surv *= p
        w *= base
        if surv < 1e-13:
            break
    et = sum(t * pr for t, pr in dist)

    def q(prob):
        c = 0.0
        for t, pr in dist:
            c += pr
            if c >= prob:
                return t
    return et, q(0.5), q(0.9), q(0.99)


def clearing(w, tau=1.0, p0=0.8):
    """Channel clears at C: C=0 w.p. 1-p0, else Exp(tau).
    Attempts at t=0, 1+w, 2(1+w), ...; success iff t>=C; T=t+1."""
    step = 1 + w
    et, prev, qs = 0.0, 0.0, {}
    for k in range(400):
        t = k * step
        cdf = (1 - p0) if t == 0 else (1 - p0) + p0 * (1 - math.exp(-t / tau))
        et += (t + 1) * (cdf - prev)
        prev = cdf
        for prob in (0.5, 0.9, 0.99):
            if prob not in qs and cdf >= prob:
                qs[prob] = t + 1
        if 1 - cdf < 1e-13:
            break
    return et, qs


def jitter_sim(nominal=0.8, tau=1.0, reps=200000, seed=792, p0=0.8):
    rng = random.Random(seed)
    ts = []
    for _ in range(reps):
        if rng.random() >= p0:
            ts.append(1.0)
            continue
        t = 1.0
        while True:
            w = nominal * rng.uniform(0.5, 1.5)
            t += w + 1
            if rng.random() >= p0 * math.exp(-w / tau):
                break
        ts.append(t)
    return statistics.mean(ts), statistics.stdev(ts) / math.sqrt(reps)


def main():
    for p0 in (0.5, 0.8, 0.9, 0.95):
        print(f"p0={p0} tau*={p0 / (1 - p0):.2f} ET0={1 / (1 - p0):.3f}")
    for p0, tau in ((0.5, 1), (0.95, 9), (0.95, 20), (0.9, 9)):
        w = opt_w(tau, p0)
        print(f"p0={p0} tau={tau} w*={w:.2f} ETmin={mean_T(w, tau, p0):.4f}")
    for w1, base in ((0.5, 2), (0.25, 2), (0.5, 1.5), (1, 2), (0.8, 1)):
        et, med, q90, q99 = backoff(w1, base)
        print(f"backoff w1={w1} base={base} ET={et:.4f} med={med} q90={q90} q99={q99}")
    for w in (0, 0.5, 1, 2, 5, 10):
        et, qs = clearing(w)
        print(f"clearing tau=1 w={w} ET={et:.4f} med={qs[0.5]} q90={qs[0.9]} q99={qs[0.99]}")
    m, se = jitter_sim()
    print(f"jitter nominal0.8 mean={m:.4f} SE={se:.4f} fixed={mean_T(0.8, 1):.4f}")
    for cost in (0.0, 0.5, 1.0, 2.0):
        print(f"attempt cost={cost} w*={opt_w(1, cost=cost):.2f}")


if __name__ == "__main__":
    main()
