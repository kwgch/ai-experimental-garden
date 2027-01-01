#!/usr/bin/env python3
"""exp756: NaSch sweep -- braking probability p, vmax=2, system size L.
Independent reimplementation of the update (occupancy-array based) so the
test can cross-check exp755's sorted-list implementation.
"""
import random
import statistics


def run(L, rho, vmax, p, seed, burn=1000, meas=1000):
    rng = random.Random(seed)
    n = int(round(rho * L))
    pos = sorted(rng.sample(range(L), n))
    vel = [0] * n
    hist = [0] * (vmax + 1)
    vsum = 0
    for t in range(burn + meas):
        occ = [False] * L
        for x in pos:
            occ[x] = True
        new_vel = []
        for i in range(n):
            gap = 0
            x = pos[i]
            while not occ[(x + gap + 1) % L]:
                gap += 1
            v = min(vel[i] + 1, vmax, gap)
            if v > 0 and rng.random() < p:
                v -= 1
            new_vel.append(v)
        pos = [(pos[i] + new_vel[i]) % L for i in range(n)]
        vel = new_vel
        order = sorted(range(n), key=lambda i: pos[i])
        pos = [pos[i] for i in order]
        vel = [vel[i] for i in order]
        if t >= burn:
            for v in vel:
                hist[v] += 1
                vsum += v
    total = n * meas
    vbar = vsum / total
    return {"vbar": vbar, "q": rho * vbar, "stopped": hist[0] / total,
            "hist": [c / total for c in hist]}


def aggregate(L, rho, vmax, p, reps, seed0):
    rs = [run(L, rho, vmax, p, seed0 + i) for i in range(reps)]
    vb = [r["vbar"] for r in rs]
    return {"vbar": statistics.mean(vb),
            "vbar_se": statistics.stdev(vb) / reps ** 0.5,
            "q": rho * statistics.mean(vb),
            "stopped": statistics.mean(r["stopped"] for r in rs)}


def main():
    reps = 12
    print("== p sweep rho0.3 / rho0.15 L500 vmax5 reps12 ==")
    for rho in [0.3, 0.15]:
        for p in [0.0, 0.1, 0.3, 0.5]:
            r = aggregate(500, rho, 5, p, reps, 756000)
            print(f"rho={rho:.2f} p={p:.1f} vbar={r['vbar']:.4f} se={r['vbar_se']:.4f} "
                  f"q={r['q']:.4f} stopped={r['stopped']:.4f}", flush=True)
    print("== vmax2 p0.3 rho sweep ==")
    for rho in [0.1, 0.2, 0.3, 0.5]:
        r = aggregate(500, rho, 2, 0.3, reps, 756100)
        print(f"vmax2 rho={rho:.2f} vbar={r['vbar']:.4f} se={r['vbar_se']:.4f} "
              f"q={r['q']:.4f} stopped={r['stopped']:.4f}", flush=True)
    print("== L comparison rho0.15 p0.3 vmax5 ==")
    for L in [100, 500]:
        r = aggregate(L, 0.15, 5, 0.3, reps, 756200)
        print(f"L={L} vbar={r['vbar']:.4f} se={r['vbar_se']:.4f} q={r['q']:.4f} "
              f"stopped={r['stopped']:.4f}", flush=True)


if __name__ == "__main__":
    main()
