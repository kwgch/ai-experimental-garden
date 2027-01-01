#!/usr/bin/env python3
"""exp755: Nagel-Schreckenberg traffic flow fundamental diagram.

Ring road, parallel update: accelerate, brake to gap, random brake w.p. p,
move. Metrics pooled over measurement steps: mean speed, flow q=rho*vbar,
stopped fraction, speed histogram (for median). Alternatives/robustness:
p=0 deterministic, uniform initial spacing, smaller L.
"""
import random
import statistics


def step(pos, vel, L, vmax, p, rng):
    n = len(pos)
    new_vel = [0] * n
    for i in range(n):
        gap = (pos[(i + 1) % n] - pos[i] - 1) % L
        v = vel[i] + 1
        if v > vmax:
            v = vmax
        if v > gap:
            v = gap
        if v > 0 and rng.random() < p:
            v -= 1
        new_vel[i] = v
    new_pos = [(pos[i] + new_vel[i]) % L for i in range(n)]
    # order is preserved (no overtaking); rotate so positions stay sorted
    # find index of minimum position to re-sort cheaply
    k = min(range(n), key=lambda i: new_pos[i])
    return new_pos[k:] + new_pos[:k], new_vel[k:] + new_vel[:k]


def run(L, rho, vmax, p, seed, burn=1000, meas=1000, uniform=False):
    rng = random.Random(seed)
    n = int(round(rho * L))
    if uniform:
        pos = sorted(int(i * L / n) for i in range(n))
    else:
        pos = sorted(rng.sample(range(L), n))
    vel = [0] * n
    for _ in range(burn):
        pos, vel = step(pos, vel, L, vmax, p, rng)
    hist = [0] * (vmax + 1)
    vsum = 0
    for _ in range(meas):
        pos, vel = step(pos, vel, L, vmax, p, rng)
        for v in vel:
            hist[v] += 1
            vsum += v
    total = n * meas
    vbar = vsum / total
    # median from histogram
    cum = 0
    median = vmax
    for v, c in enumerate(hist):
        cum += c
        if cum >= total / 2:
            median = v
            break
    return {"vbar": vbar, "q": rho * vbar, "stopped": hist[0] / total,
            "median": median, "hist": [c / total for c in hist]}


def aggregate(L, rho, vmax, p, reps, seed0, uniform=False):
    rs = [run(L, rho, vmax, p, seed0 + i, uniform=uniform) for i in range(reps)]
    vb = [r["vbar"] for r in rs]
    return {
        "vbar": statistics.mean(vb),
        "vbar_se": (statistics.stdev(vb) / reps ** 0.5) if reps > 1 else 0.0,
        "q": rho * statistics.mean(vb),
        "stopped": statistics.mean(r["stopped"] for r in rs),
        "median": statistics.median(r["median"] for r in rs),
        "hist": [statistics.mean(r["hist"][v] for r in rs) for v in range(vmax + 1)],
    }


def main():
    reps = 16
    print("== main sweep L500 vmax5 p0.3 reps16 ==")
    for rho in [0.05, 0.1, 0.15, 0.2, 0.3, 0.5]:
        r = aggregate(500, rho, 5, 0.3, reps, 755000)
        print(f"rho={rho:.2f} vbar={r['vbar']:.4f} se={r['vbar_se']:.4f} "
              f"q={r['q']:.4f} stopped={r['stopped']:.4f} median={r['median']} "
              f"hist={[round(h,3) for h in r['hist']]}", flush=True)
    print("== alternative p=0 rho0.2 ==")
    r = aggregate(500, 0.2, 5, 0.0, reps, 755100)
    print(f"p0 rho0.2 vbar={r['vbar']:.4f} se={r['vbar_se']:.4f} q={r['q']:.4f} "
          f"stopped={r['stopped']:.4f} median={r['median']} hist={[round(h,3) for h in r['hist']]}", flush=True)
    print("== uniform initial rho0.2 ==")
    r = aggregate(500, 0.2, 5, 0.3, reps, 755200, uniform=True)
    print(f"uniform rho0.2 vbar={r['vbar']:.4f} se={r['vbar_se']:.4f} q={r['q']:.4f} "
          f"stopped={r['stopped']:.4f} median={r['median']} hist={[round(h,3) for h in r['hist']]}", flush=True)
    print("== robustness L200 rho0.15 ==")
    r = aggregate(200, 0.15, 5, 0.3, reps, 755300)
    print(f"L200 rho0.15 vbar={r['vbar']:.4f} se={r['vbar_se']:.4f} q={r['q']:.4f} "
          f"stopped={r['stopped']:.4f} median={r['median']}", flush=True)


if __name__ == "__main__":
    main()
