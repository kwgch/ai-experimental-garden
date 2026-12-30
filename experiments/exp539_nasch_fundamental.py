#!/usr/bin/env python3
"""Nagel-Schreckenberg traffic fundamental diagram.

Ring of L cells, N cars, vmax, randomization p. Update: accelerate,
brake to gap, randomize (v-1 w.p. p), move. Cars never overtake, so
cyclic order is preserved and positions can live on the infinite line
(gap of last car wraps by +L); no sorting needed.

Deterministic alternative (p=0): exact triangular diagram
q = min(vmax*rho, 1-rho), qmax = vmax/(vmax+1) at rho = 1/(vmax+1).
With p>0 free speed is vmax-p and the jam branch is ~ w(1-rho) with
wave speed w set by jam discharge headway; intersection predicts
rho_c = w/(vmax-p+w), qmax = (vmax-p)*rho_c.
"""
import numpy as np


def simulate(L, N, vmax, p, steps, burn, rng, init="random"):
    if init == "random":
        pos = np.sort(rng.choice(L, size=N, replace=False)).astype(np.int64)
    elif init == "uniform":
        pos = (np.arange(N) * L // N).astype(np.int64)
    elif init == "megajam":
        pos = np.arange(N, dtype=np.int64)
    else:
        raise ValueError(init)
    vel = np.full(N, vmax, dtype=np.int64)
    if init == "megajam":
        vel[:] = 0
    speed_sum = 0.0
    stopped_sum = 0.0
    medians = []
    count = 0
    for t in range(steps):
        gaps = np.empty(N, dtype=np.int64)
        gaps[:-1] = pos[1:] - pos[:-1] - 1
        gaps[-1] = pos[0] + L - pos[-1] - 1
        vel = np.minimum(vel + 1, vmax)
        vel = np.minimum(vel, gaps)
        if p > 0:
            slow = (rng.random(N) < p) & (vel > 0)
            vel = vel - slow
        pos = pos + vel
        if t >= burn:
            speed_sum += vel.mean()
            stopped_sum += (vel == 0).mean()
            if t % 200 == 0:
                medians.append(float(np.median(vel)))
            count += 1
    return {
        "mean_speed": speed_sum / count,
        "stopped_frac": stopped_sum / count,
        "median_speed": float(np.median(medians)) if medians else float("nan"),
    }


def sweep(vmax, p, densities, L=1000, reps=6, steps=3000, burn=1000, seed=539):
    rng = np.random.default_rng(seed)
    rows = []
    for rho in densities:
        N = int(round(rho * L))
        res = [simulate(L, N, vmax, p, steps, burn, rng) for _ in range(reps)]
        ms = np.array([r["mean_speed"] for r in res])
        rows.append({
            "rho": N / L, "q": (N / L) * ms.mean(),
            "q_se": (N / L) * ms.std(ddof=1) / np.sqrt(reps),
            "mean_speed": ms.mean(),
            "stopped": np.mean([r["stopped_frac"] for r in res]),
            "median_speed": np.median([r["median_speed"] for r in res]),
        })
        print(f"vmax={vmax} p={p} rho={N/L:.3f} q={rows[-1]['q']:.4f} "
              f"se={rows[-1]['q_se']:.4f} vmean={ms.mean():.3f} "
              f"vmed={rows[-1]['median_speed']:.1f} stopped={rows[-1]['stopped']:.3f}",
              flush=True)
    return rows


def main():
    densities = [0.02, 0.05, 0.08, 0.10, 0.13, 0.167, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60]
    out = {}
    for label, vmax, p in [("det", 5, 0.0), ("p05", 5, 0.5), ("vmax2", 2, 0.5)]:
        rows = sweep(vmax, p, densities, seed=539 + vmax)
        best = max(rows, key=lambda r: r["q"])
        out[label] = (rows, best)
        print(f"SUMMARY {label}: qmax={best['q']:.4f} at rho={best['rho']:.3f}")
    rows, _ = out["p05"]
    for rho in (0.02, 0.05, 0.30, 0.50):
        r = min(rows, key=lambda r: abs(r["rho"] - rho))
        print(f"p05 rho={r['rho']:.3f} q={r['q']:.4f} vmean={r['mean_speed']:.3f} "
              f"vmed={r['median_speed']:.1f} stopped={r['stopped']:.3f}")


if __name__ == "__main__":
    main()
