#!/usr/bin/env python3
"""Experiment 294 (follow-up, Uncertainty 293): can fixed-share / discounted
Hedge adapt to a best-expert switch, where plain Hedge could not (exp291)?

Same setting as exp291 switch: K=100, T=10000, eta=sqrt(8 ln K / T)=0.0607,
best expert p=0.4, others 0.5, best switches 0 -> 1 at T/2. All algorithms
see identical loss streams (paired comparison). Regret vs best single expert
in hindsight (exp291 definition; can go negative under switch) and vs the
segment oracle (best per half). Stationary condition measures adaptation cost.
Scale via env EXP294_SCALE (reps).
"""
import math
import os
import statistics

import numpy as np

K, T = 100, 10000
ETA = math.sqrt(8 * math.log(K) / T)


def run(rng, reps, switch):
    """Return dict name -> (regret_single list, regret_segment list)."""
    p = np.full(K, 0.5)
    p[0] = 0.4
    # state per algorithm: cumulative (possibly discounted) loss, or weights
    cum = {name: np.zeros((reps, K)) for name in
           ("plain", "disc99", "disc999", "restart1200", "oracle_restart")}
    w = {name: np.full((reps, K), 1.0 / K) for name in
         ("fs1e-4", "fs1e-3", "fs1e-2")}
    fs_alpha = {"fs1e-4": 1e-4, "fs1e-3": 1e-3, "fs1e-2": 1e-2}
    gamma = {"disc99": 0.99, "disc999": 0.999}
    losses = {name: np.zeros(reps) for name in
              list(cum) + list(w) + ["ftl", "uniform"]}
    cum_true = np.zeros((reps, K))
    cum_first = None
    for t in range(T):
        if switch and t == T // 2:
            cum_first = cum_true.copy()
            p = np.full(K, 0.5)
            p[1] = 0.4
            cum["oracle_restart"][:] = 0.0
        if t > 0 and t % 1200 == 0:
            cum["restart1200"][:] = 0.0
        loss = (rng.random((reps, K)) < p).astype(float)
        for name, c in cum.items():
            z = np.exp(-ETA * (c - c.min(axis=1, keepdims=True)))
            wt = z / z.sum(axis=1, keepdims=True)
            losses[name] += (wt * loss).sum(axis=1)
        for name, wt in w.items():
            losses[name] += (wt * loss).sum(axis=1)
        pick = cum_true.argmin(axis=1)
        losses["ftl"] += loss[np.arange(reps), pick]
        losses["uniform"] += loss.mean(axis=1)
        # updates
        for name in cum:
            if name in gamma:
                cum[name] = gamma[name] * cum[name] + loss
            else:
                cum[name] += loss
        for name, wt in w.items():
            wt *= np.exp(-ETA * loss)
            wt /= wt.sum(axis=1, keepdims=True)
            a = fs_alpha[name]
            w[name] = (1 - a) * wt + a / K
        cum_true += loss
    best_single = cum_true.min(axis=1)
    if switch and cum_first is not None:
        best_segment = cum_first.min(axis=1) + (cum_true - cum_first).min(axis=1)
    else:
        best_segment = best_single
    return {name: ((v - best_single).tolist(), (v - best_segment).tolist())
            for name, v in losses.items()}


def summ(vals):
    n = len(vals)
    mean = statistics.fmean(vals)
    sd = statistics.pstdev(vals)
    return mean, statistics.median(vals), sd, sd / math.sqrt(n)


def main():
    scale = float(os.environ.get("EXP294_SCALE", "1"))
    reps = max(4, int(128 * scale))
    print(f"scale={scale} reps={reps} K={K} T={T} eta={ETA:.4f}")
    for switch, seed in ((True, 29401), (False, 29402)):
        res = run(np.random.default_rng(seed), reps, switch)
        label = "switch" if switch else "stationary"
        print(f"{label}:")
        for name, (single, segment) in res.items():
            m, med, sd, se = summ(single)
            ms, _, _, _ = summ(segment)
            print(f"  {name} regret_single_mean={m:.2f} median={med:.2f} "
                  f"sd={sd:.2f} se={se:.2f} regret_segment_mean={ms:.2f}")
        if switch:
            # paired difference fs1e-4 minus fs1e-2
            diffs = [a - b for a, b in zip(res["fs1e-4"][0], res["fs1e-2"][0])]
            m, med, sd, se = summ(diffs)
            print(f"  paired fs1e-4 - fs1e-2: mean={m:.2f} median={med:.2f} se={se:.2f}")
            # second seed for headline algorithms (noise check)
            res2 = run(np.random.default_rng(29403), reps, True)
            for name in ("plain", "fs1e-2", "disc999"):
                m, med, sd, se = summ(res2[name][0])
                print(f"  seed2 {name} regret_single_mean={m:.2f} se={se:.2f}")


if __name__ == "__main__":
    main()
