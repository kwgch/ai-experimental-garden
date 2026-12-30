#!/usr/bin/env python3
"""exp536 follow-up (exp535系): Family-Vicsek collapse, t90 scaling,
p_stick=0.5 robustness, neighbour height-difference correlation.

Collapse check: c(L) = w(L, t=L^z)/L^alpha should be L-independent
for KPZ (alpha=1/2, z=3/2); compare coefficient of variation across
L for z=3/2 vs EW-like z=2 (same alpha). t90: first checkpoint where
w >= 0.9*w_sat(L) with w_sat from late checkpoints; slope vs L = z.
Neighbour ratio C1/(2 w^2), C1=< (h_{i+1}-h_i)^2 >: =1 if heights
independent across columns, <<1 if interface is locally smooth.
"""
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp535_transfer_fd_ballistic import grow, mean_se, slope_loglog, width


def cv(vals):
    return statistics.stdev(vals) / statistics.mean(vals)


def main():
    # collapse + t90 from same runs
    data = {}
    for L, reps in ((32, 16), (64, 14), (128, 12)):
        t_end = 6 * L ** 1.5
        # geometric checkpoints
        cks, t = [], 4.0
        while t < t_end:
            cks.append(t)
            t *= 1.5
        cks.append(t_end)
        per_t = {t: [] for t in cks}
        c1_ratio = []
        for r in range(reps):
            ck, h = grow(L, t_end, seed=3000 + 100 * L + r, checkpoints=cks)
            for t in cks:
                per_t[t].append(ck[t][0])
            w = width(h)
            c1 = statistics.mean((h[(i + 1) % L] - h[i]) ** 2 for i in range(L))
            c1_ratio.append(c1 / (2 * w * w))
        data[L] = (cks, {t: statistics.mean(per_t[t]) for t in cks})
        m, se = mean_se(c1_ratio)
        print(f"L={L} reps={reps} C1/(2w^2)={m:.4f} SE={se:.4f}")
        for t in cks:
            print(f"  t={t:.1f} w={data[L][1][t]:.4f}")

    def w_at(L, t_target):
        cks, wm = data[L]
        # log-log interpolation
        import math
        pts = sorted(wm.items())
        if t_target <= pts[0][0]:
            return pts[0][1]
        for (t0, w0), (t1, w1) in zip(pts, pts[1:]):
            if t0 <= t_target <= t1:
                f = (math.log(t_target) - math.log(t0)) / (math.log(t1) - math.log(t0))
                return math.exp(math.log(w0) + f * (math.log(w1) - math.log(w0)))
        return pts[-1][1]

    for z in (1.5, 2.0):
        cs = [w_at(L, L ** z) / L ** 0.5 for L in data]
        print(f"collapse z={z}: c(L)={[round(c, 4) for c in cs]} CV={cv(cs):.4f}")

    t90s = []
    for L in data:
        cks, wm = data[L]
        late = [wm[t] for t in cks if t >= 3 * L ** 1.5]
        w_sat = statistics.mean(late)
        t90 = next((t for t in cks if wm[t] >= 0.9 * w_sat), cks[-1])
        t90s.append((L, t90))
        print(f"L={L} w_sat={w_sat:.4f} t90={t90:.1f}")
    print(f"t90 slope vs L (z estimate)={slope_loglog(t90s):.4f}")

    # p_stick robustness in growth regime
    growth_t = [8, 16, 32, 64, 128, 256]
    for p in (1.0, 0.5):
        per_t = {t: [] for t in growth_t}
        for r in range(16):
            ck, h = grow(512, 256, seed=4000 + r, checkpoints=growth_t, p_stick=p)
            for t in growth_t:
                per_t[t].append(ck[t][0])
        beta = slope_loglog([(t, statistics.mean(per_t[t])) for t in growth_t])
        m, se = mean_se(per_t[128])
        print(f"p_stick={p} beta={beta:.4f} w128={m:.4f} SE={se:.4f}")


if __name__ == "__main__":
    main()
