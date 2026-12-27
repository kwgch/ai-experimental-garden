#!/usr/bin/env python3
"""Experiment 291: Hedge (multiplicative weights) vs FTL vs uniform.

Adversarial K=2 (punish the favored expert), stationary Bernoulli experts
(p_best=0.4, others 0.5), eta sensitivity, best-expert switch, K scaling.
Regret = algorithm loss - best single expert loss in hindsight.
Scale via env EXP291_SCALE for smoke runs.
"""
import math
import os
import statistics

import numpy as np


def adversarial(T=10000):
    eta = math.sqrt(8 * math.log(2) / T)
    # FTL: adversary punishes picked expert
    cum = [0.0, 0.0]
    ftl_loss = 0.0
    for _ in range(T):
        pick = 0 if cum[0] <= cum[1] else 1
        cum[pick] += 1.0
        ftl_loss += 1.0
    ftl_regret = ftl_loss - min(cum)
    # Hedge: adversary punishes higher-weight expert
    cum = [0.0, 0.0]
    hedge_loss = 0.0
    for _ in range(T):
        a = math.exp(-eta * cum[0])
        b = math.exp(-eta * cum[1])
        w0 = a / (a + b)
        if w0 >= 0.5:
            hedge_loss += w0
            cum[0] += 1.0
        else:
            hedge_loss += 1.0 - w0
            cum[1] += 1.0
    hedge_regret = hedge_loss - min(cum)
    uniform_regret = 0.5 * T - min(cum)
    return eta, ftl_regret, hedge_regret, uniform_regret


def stationary(rng, reps, K, T, etas, switch=False, block=1):
    """Return dict name -> list of regrets. Exact per-round if block=1;
    block>1 freezes weights within a block (used only for K=10000)."""
    p = np.full(K, 0.5)
    p[0] = 0.4
    cum = np.zeros((reps, K))
    losses = {name: np.zeros(reps) for name in etas}
    losses["ftl"] = np.zeros(reps)
    losses["uniform"] = np.zeros(reps)
    steps = T // block
    for s in range(steps):
        if switch and s == steps // 2:
            p = np.full(K, 0.5)
            p[1] = 0.4
        if block == 1:
            loss = (rng.random((reps, K)) < p).astype(float)
        else:
            loss = rng.binomial(block, p, size=(reps, K)).astype(float)
        for name, eta in etas.items():
            z = np.exp(-eta * (cum - cum.min(axis=1, keepdims=True)))
            w = z / z.sum(axis=1, keepdims=True)
            losses[name] += (w * loss).sum(axis=1)
        pick = cum.argmin(axis=1)
        losses["ftl"] += loss[np.arange(reps), pick]
        losses["uniform"] += loss.mean(axis=1)
        cum += loss
    best = cum.min(axis=1)
    return {name: (v - best).tolist() for name, v in losses.items()}


def summ(vals):
    n = len(vals)
    mean = statistics.fmean(vals)
    sd = statistics.pstdev(vals)
    return mean, statistics.median(vals), sd, sd / math.sqrt(n)


def main():
    scale = float(os.environ.get("EXP291_SCALE", "1"))
    reps = max(4, int(200 * scale))
    T = 10000
    eta, ftl_r, hedge_r, uni_r = adversarial(T)
    print(f"scale={scale} reps={reps} T={T}")
    print(f"adversarial K=2 eta={eta:.4f} ftl_regret={ftl_r:.1f} "
          f"hedge_regret={hedge_r:.2f} uniform_regret_vs_hedge_best={uni_r:.1f} "
          f"bound_sqrt(TlnK/2)={math.sqrt(T * math.log(2) / 2):.1f}")

    rng = np.random.default_rng(29101)
    eta100 = math.sqrt(8 * math.log(100) / T)
    etas = {"hedge_tuned": eta100, "hedge_eta/4": eta100 / 4,
            "hedge_eta*4": eta100 * 4}
    res = stationary(rng, reps, 100, T, etas)
    print(f"stationary K=100 eta_tuned={eta100:.4f} reps={reps}")
    for name, vals in res.items():
        m, med, sd, se = summ(vals)
        print(f"  {name} regret_mean={m:.2f} median={med:.2f} sd={sd:.2f} se={se:.2f}")
    res2 = stationary(np.random.default_rng(29102), max(4, reps // 2), 100, T,
                      {"hedge_tuned": eta100})
    m, med, sd, se = summ(res2["hedge_tuned"])
    print(f"  hedge_tuned seed2 regret_mean={m:.2f} median={med:.2f} se={se:.2f}")
    m, med, sd, se = summ(res2["ftl"])
    print(f"  ftl seed2 regret_mean={m:.2f} median={med:.2f} se={se:.2f}")

    res_sw = stationary(np.random.default_rng(29103), reps, 100, T,
                        {"hedge_tuned": eta100}, switch=True)
    print("switch K=100 best expert changes at T/2")
    for name in ("hedge_tuned", "ftl", "uniform"):
        m, med, sd, se = summ(res_sw[name])
        print(f"  {name} regret_mean={m:.2f} median={med:.2f} sd={sd:.2f} se={se:.2f}")

    reps_big = max(2, int(20 * scale))
    eta_big = math.sqrt(8 * math.log(10000) / T)
    res_big = stationary(np.random.default_rng(29104), reps_big, 10000, T,
                         {"hedge_tuned": eta_big}, block=20)
    print(f"stationary K=10000 eta_tuned={eta_big:.4f} reps={reps_big} block=20")
    for name in ("hedge_tuned", "ftl", "uniform"):
        m, med, sd, se = summ(res_big[name])
        print(f"  {name} regret_mean={m:.2f} median={med:.2f} sd={sd:.2f} se={se:.2f}")


if __name__ == "__main__":
    main()
