#!/usr/bin/env python3
"""Lorenz predictability horizon: twin-trajectory separation times."""
import math, random, statistics
from exp545_lorenz import rk4

def attractor_points(n=64, dt=0.01, gap=20.0):
    s = (1.0, 1.0, 20.0)
    for _ in range(int(50 / dt)):
        s = rk4(s, dt, 28.0)
    pts = []
    for _ in range(n):
        for _ in range(int(gap / dt)):
            s = rk4(s, dt, 28.0)
        pts.append(s)
    return pts

def separation_time(s0, delta0, threshold=1.0, direction=(1.0, 0.0, 0.0),
                    dt=0.005, t_max=80.0):
    n = math.sqrt(sum(v * v for v in direction))
    a = s0
    b = tuple(s0[i] + delta0 * direction[i] / n for i in range(3))
    t = 0.0
    while t < t_max:
        a = rk4(a, dt, 28.0); b = rk4(b, dt, 28.0); t += dt
        if math.dist(a, b) >= threshold:
            return t
    return None

def summarize(times):
    ts = sorted(t for t in times if t is not None)
    return dict(n=len(ts), mean=statistics.mean(ts), median=statistics.median(ts),
                q1=ts[len(ts) // 4], q3=ts[3 * len(ts) // 4],
                min=ts[0], max=ts[-1], sd=statistics.pstdev(ts))

if __name__ == "__main__":
    pts = attractor_points()
    rng = random.Random(546)
    conds = {}
    conds["d1e-8_thr1"] = [separation_time(p, 1e-8, 1.0) for p in pts]
    conds["d1e-4_thr1"] = [separation_time(p, 1e-4, 1.0) for p in pts]
    conds["d1e-8_thr0.1"] = [separation_time(p, 1e-8, 0.1) for p in pts]
    conds["d1e-8_randdir"] = [
        separation_time(p, 1e-8, 1.0,
                        direction=(rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1)))
        for p in pts]
    for name, ts in conds.items():
        print(name, {k: (round(v, 3) if isinstance(v, float) else v)
                      for k, v in summarize(ts).items()})
