#!/usr/bin/env python3
"""exp535 transfer F x D: ballistic deposition interface roughness.

Motif F (universality, exp517/509): KPZ exponents beta=1/3 growth,
alpha=1/2 saturation should transfer to ballistic deposition (BD),
a substrate not yet in the Garden. Motif D (finite-size drift,
exp533 Eden slope 0.473 vs 0.5): measured exponents at accessible
sizes drift from asymptotic values, direction unknown a priori.
Alternative mechanism: random deposition (RD, no side sticking)
has exact beta=1/2, w=sqrt(t), no saturation.
BD rule: column i uniform; h_i <- max(h_i+1, h_{i-1}, h_{i+1}).
t = depositions / L (monolayers). w = population sd of h.
Summary: mean over replicas with SE; height skewness pooled
(mean vs median separation check for heavy-tail summary choice).
"""
import math
import random
import statistics


def slope_loglog(points):
    xs = [math.log(x) for x, _ in points]
    ys = [math.log(y) for _, y in points]
    mx, my = statistics.mean(xs), statistics.mean(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)


def width(h):
    m = statistics.mean(h)
    return math.sqrt(sum((x - m) ** 2 for x in h) / len(h))


def grow(L, t_end, seed, checkpoints=(), mode="bd", p_stick=1.0):
    """Return dict t->(w, mean_h), final heights, w time series if asked."""
    rng = random.Random(seed)
    h = [0] * L
    ck = {}
    targets = {int(round(t * L)): t for t in checkpoints}
    total = int(round(t_end * L))
    series = []
    for step in range(1, total + 1):
        i = rng.randrange(L)
        if mode == "rd":
            h[i] += 1
        elif p_stick >= 1.0 or rng.random() < p_stick:
            cand = h[i] + 1
            left = h[i - 1]
            right = h[(i + 1) % L]
            if left > cand:
                cand = left
            if right > cand:
                cand = right
            h[i] = cand
        else:
            h[i] += 1
        if step in targets:
            ck[targets[step]] = (width(h), statistics.mean(h))
    return ck, h


def mean_se(vals):
    m = statistics.mean(vals)
    if len(vals) < 2:
        return m, 0.0
    return m, statistics.stdev(vals) / math.sqrt(len(vals))


def skewness(vals):
    m = statistics.mean(vals)
    sd = math.sqrt(sum((x - m) ** 2 for x in vals) / len(vals))
    if sd == 0:
        return 0.0
    return sum(((x - m) / sd) ** 3 for x in vals) / len(vals)


def main():
    growth_t = [8, 16, 32, 64, 128, 256]
    for mode in ("bd", "rd"):
        reps = 24
        per_t = {t: [] for t in growth_t}
        vel, skews, med_gap = [], [], []
        for r in range(reps):
            ck, h = grow(512, 256, seed=1000 + r, checkpoints=growth_t, mode=mode)
            for t in growth_t:
                per_t[t].append(ck[t][0])
            vel.append(ck[256][1] / 256)
            if mode == "bd":
                # skewness at final t (growth regime for L=512)
                skews.append(skewness(h))
                med_gap.append(statistics.mean(h) - statistics.median(h))
        pts = [(t, statistics.mean(per_t[t])) for t in growth_t if t >= 8]
        beta = slope_loglog(pts)
        print(f"{mode} growth L=512 reps={reps} beta[8,256]={beta:.4f}")
        for t in growth_t:
            m, se = mean_se(per_t[t])
            print(f"  t={t} w={m:.4f} SE={se:.4f}")
        m, se = mean_se(vel)
        print(f"  velocity mean_h/t at t=256: {m:.4f} SE={se:.4f}")
        if skews:
            m, se = mean_se(skews)
            print(f"  height skewness per replica: {m:.4f} SE={se:.4f}")
            m, se = mean_se(med_gap)
            print(f"  mean-median height gap: {m:.4f} SE={se:.4f}")

    # saturation: t_end = 5*L^1.5 monolayers, w averaged over checkpoints
    # in second half (correlated within replica; SE across replicas)
    sat = {}
    for L, reps in ((16, 24), (32, 20), (64, 16), (128, 12)):
        t_end = 5 * L ** 1.5
        cks = [t_end * f for f in (0.5, 0.625, 0.75, 0.875, 1.0)]
        ws = []
        for r in range(reps):
            ck, h = grow(L, t_end, seed=2000 + 100 * L + r, checkpoints=cks)
            ws.append(statistics.mean(ck[t][0] for t in cks))
        sat[L] = ws
        m, se = mean_se(ws)
        print(f"sat L={L} reps={reps} t_end={t_end:.0f} w_sat={m:.4f} SE={se:.4f}")
    alpha = slope_loglog([(L, statistics.mean(sat[L])) for L in sat])
    print(f"alpha saturation slope={alpha:.4f}")
    print(f"w_sat ratio L128/L16={statistics.mean(sat[128]) / statistics.mean(sat[16]):.4f}")


if __name__ == "__main__":
    main()
