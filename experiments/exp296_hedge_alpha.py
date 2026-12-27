#!/usr/bin/env python3
"""Experiment 296 (follow-up, Uncertainty 296): fixed-share alpha fine sweep
around the collapse threshold alpha ~ eta*delta, eta retuning for discounted
Hedge and periodic restart, switch-frequency and delta dependence.

Same base setting as exp291/294: K=100, T=10000, eta=sqrt(8 ln K / T)=0.0607,
best expert p=0.5-delta, others 0.5. All algorithms in a condition see
identical loss streams (paired). Regret vs best single expert in hindsight.
Scale via env EXP296_SCALE (reps).
"""
import math
import os
import statistics

import numpy as np

K, T = 100, 10000
ETA = math.sqrt(8 * math.log(K) / T)


def run(rng, reps, switch_times, best_seq, delta, algos):
    """algos: list of (name, kind, params). kind in fs/disc/restart.
    Returns dict name -> regret_single list."""
    p = np.full(K, 0.5)
    p[best_seq[0]] = 0.5 - delta
    state = {}
    for name, kind, _ in algos:
        if kind == "fs":
            state[name] = np.full((reps, K), 1.0 / K)
        else:
            state[name] = np.zeros((reps, K))
    losses = {name: np.zeros(reps) for name, _, _ in algos}
    cum_true = np.zeros((reps, K))
    seg_bounds = [0] + list(switch_times) + [T]
    seg_cums = []
    exp_neg_eta = math.exp(-ETA)
    for t in range(T):
        if t in switch_times:
            seg_cums.append(cum_true.copy())
            idx = switch_times.index(t) + 1
            p = np.full(K, 0.5)
            p[best_seq[idx]] = 0.5 - delta
        loss = (rng.random((reps, K)) < p).astype(float)
        fs_factor = np.where(loss > 0, exp_neg_eta, 1.0)
        for name, kind, params in algos:
            if kind == "fs":
                wt = state[name]
            else:
                c = state[name]
                eta = ETA * params.get("eta_scale", 1.0)
                z = np.exp(-eta * (c - c.min(axis=1, keepdims=True)))
                wt = z / z.sum(axis=1, keepdims=True)
            losses[name] += (wt * loss).sum(axis=1)
        for name, kind, params in algos:
            if kind == "fs":
                wt = state[name] * fs_factor
                wt /= wt.sum(axis=1, keepdims=True)
                a = params["alpha"]
                state[name] = (1 - a) * wt + a / K
            elif kind == "disc":
                state[name] = params["gamma"] * state[name] + loss
            else:  # restart
                state[name] = state[name] + loss
                if (t + 1) % params["period"] == 0:
                    state[name][:] = 0.0
        cum_true += loss
    best_single = cum_true.min(axis=1)
    return {name: (v - best_single).tolist() for name, v in losses.items()}


def summ(vals):
    n = len(vals)
    sd = statistics.pstdev(vals)
    return statistics.fmean(vals), statistics.median(vals), sd, sd / math.sqrt(n)


def report(label, res, pairs=()):
    print(f"{label}:")
    for name, vals in res.items():
        m, med, sd, se = summ(vals)
        print(f"  {name} regret_mean={m:.2f} median={med:.2f} sd={sd:.2f} se={se:.2f}")
    for a, b in pairs:
        if a in res and b in res:
            diffs = [x - y for x, y in zip(res[a], res[b])]
            m, med, sd, se = summ(diffs)
            print(f"  paired {a} - {b}: mean={m:.2f} median={med:.2f} se={se:.2f}")


def fs(a):
    return (f"fs{a:g}", "fs", {"alpha": a})


def main():
    scale = float(os.environ.get("EXP296_SCALE", "1"))
    reps = max(4, int(64 * scale))
    print(f"scale={scale} reps={reps} K={K} T={T} eta={ETA:.4f} "
          f"eta*delta(0.1)={ETA*0.1:.5f} eta*delta(0.05)={ETA*0.05:.5f}")
    algos = [fs(a) for a in (1e-4, 3e-4, 1e-3, 3e-3, 6e-3, 1e-2)] + [
        ("disc999_eta", "disc", {"gamma": 0.999}),
        ("disc999_eta/4", "disc", {"gamma": 0.999, "eta_scale": 0.25}),
        ("restart1200_eta", "restart", {"period": 1200}),
        ("restart1200_eta*4", "restart", {"period": 1200, "eta_scale": 4.0}),
        ("restart600_eta*4", "restart", {"period": 600, "eta_scale": 4.0}),
    ]
    res = run(np.random.default_rng(29601), reps, [T // 2], [0, 1], 0.1, algos)
    report("switch1 delta0.1", res,
           pairs=[("fs0.006", "fs0.0001"), ("disc999_eta/4", "disc999_eta"),
                  ("restart1200_eta*4", "restart1200_eta")])
    res2 = run(np.random.default_rng(29602), reps, [T // 2], [0, 1], 0.1,
               [fs(1e-4), fs(6e-3)])
    report("switch1 delta0.1 seed2", res2, pairs=[("fs0.006", "fs0.0001")])
    res3 = run(np.random.default_rng(29603), reps, [3333, 6666], [0, 1, 2], 0.1,
               [fs(1e-4), fs(1e-3), fs(3e-3)])
    report("switch2 delta0.1", res3, pairs=[("fs0.001", "fs0.0001")])
    res4 = run(np.random.default_rng(29604), reps, [T // 2], [0, 1], 0.05,
               [fs(1e-3), fs(3e-3), fs(6e-3)])
    report("switch1 delta0.05", res4, pairs=[("fs0.003", "fs0.001")])


if __name__ == "__main__":
    main()
