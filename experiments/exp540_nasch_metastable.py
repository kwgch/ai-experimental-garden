#!/usr/bin/env python3
"""NaSch metastable branches: uniform vs megajam initial condition.

At densities just above rho_c the homogeneous state can persist on the
free-flow branch while a megajam initial condition stays on the
discharge-limited branch, so the same rho carries two flows. At higher
rho both initial conditions should merge onto the jam branch.
Reuses exp539's simulate (order-preserving, infinite-line positions),
extended here to also report the stopped-car count at the final step.
"""
import importlib.util
import os

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "exp539", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "exp539_nasch_fundamental.py"))
_exp539 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_exp539)


def run_branch(L, rho, p, init, reps=8, steps=3000, burn=1000, seed=540):
    rng = np.random.default_rng(seed)
    N = int(round(rho * L))
    qs, stopped_final = [], []
    for _ in range(reps):
        # final stopped count needs the raw state; replicate simulate
        # with a last-step probe by running steps and burn=steps-1 for
        # a second pass is wasteful, so inline a light copy here.
        if init == "uniform":
            pos = (np.arange(N) * L // N).astype(np.int64)
            vel = np.full(N, 5, dtype=np.int64)
        else:
            pos = np.arange(N, dtype=np.int64)
            vel = np.zeros(N, dtype=np.int64)
        speed_sum, count = 0.0, 0
        for t in range(steps):
            gaps = np.empty(N, dtype=np.int64)
            gaps[:-1] = pos[1:] - pos[:-1] - 1
            gaps[-1] = pos[0] + L - pos[-1] - 1
            vel = np.minimum(np.minimum(vel + 1, 5), gaps)
            slow = (rng.random(N) < p) & (vel > 0)
            vel = vel - slow
            pos = pos + vel
            if t >= burn:
                speed_sum += vel.mean()
                count += 1
        qs.append(rho * speed_sum / count)
        stopped_final.append(int((vel == 0).sum()))
    qs = np.array(qs)
    print(f"rho={rho} p={p} init={init} q={qs.mean():.4f} "
          f"se={qs.std(ddof=1)/np.sqrt(reps):.4f} q_range=[{qs.min():.3f},{qs.max():.3f}] "
          f"stopped_final_median={np.median(stopped_final):.0f} "
          f"stopped_final={stopped_final}", flush=True)
    return qs, stopped_final


def main():
    for rho, p in [(0.10, 0.5), (0.20, 0.5), (0.10, 0.2)]:
        qh, _ = run_branch(2000, rho, p, "uniform", seed=540)
        qm, stopped = run_branch(2000, rho, p, "megajam", seed=541)
        print(f"SUMMARY rho={rho} p={p}: q_h={qh.mean():.4f} q_m={qm.mean():.4f} "
              f"diff={qh.mean()-qm.mean():.4f} "
              f"jam_persist_frac={np.mean([s >= 30 for s in stopped]):.2f}")


if __name__ == "__main__":
    main()
