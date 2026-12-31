"""exp693: Vicsek flocking order parameter vs noise eta.

N particles, constant speed v, align to mean direction of neighbors
within R (including self), then add uniform noise in [-eta, eta].
Periodic box. phi = |mean unit velocity|.
"""
import math
import random
import statistics


def order_parameter(thetas):
    n = len(thetas)
    sx = sum(math.cos(t) for t in thetas) / n
    sy = sum(math.sin(t) for t in thetas) / n
    return math.hypot(sx, sy)


def run(n=400, L=20.0, R=1.0, v=0.1, eta=1.0, steps=500, burn=300,
        seed=0, align="local", record_first_above=None):
    """align: 'local' | 'global' | 'none'. Returns dict of measurements."""
    rng = random.Random(seed)
    xs = [rng.random() * L for _ in range(n)]
    ys = [rng.random() * L for _ in range(n)]
    th = [rng.uniform(-math.pi, math.pi) for _ in range(n)]
    ncell = max(1, int(L / R))
    cell = L / ncell
    phi_sum = 0.0
    phi_cnt = 0
    first_above = None
    block_var_sum = 0.0
    block_cnt = 0
    for step in range(steps):
        cos_t = [math.cos(t) for t in th]
        sin_t = [math.sin(t) for t in th]
        if align == "global":
            mx = sum(cos_t)
            my = sum(sin_t)
            base = math.atan2(my, mx)
            new_th = [base + rng.uniform(-eta, eta) for _ in range(n)]
        elif align == "none":
            new_th = list(th)
        else:
            cells = [[] for _ in range(ncell * ncell)]
            for i in range(n):
                cx = int(xs[i] / cell) % ncell
                cy = int(ys[i] / cell) % ncell
                cells[cy * ncell + cx].append(i)
            R2 = R * R
            new_th = [0.0] * n
            for i in range(n):
                cx = int(xs[i] / cell) % ncell
                cy = int(ys[i] / cell) % ncell
                sx = 0.0
                sy = 0.0
                xi, yi = xs[i], ys[i]
                for dy in (-1, 0, 1):
                    row = ((cy + dy) % ncell) * ncell
                    for dx in (-1, 0, 1):
                        for j in cells[row + ((cx + dx) % ncell)]:
                            ddx = xs[j] - xi
                            ddy = ys[j] - yi
                            if ddx > L / 2:
                                ddx -= L
                            elif ddx < -L / 2:
                                ddx += L
                            if ddy > L / 2:
                                ddy -= L
                            elif ddy < -L / 2:
                                ddy += L
                            if ddx * ddx + ddy * ddy <= R2:
                                sx += cos_t[j]
                                sy += sin_t[j]
                new_th[i] = math.atan2(sy, sx) + rng.uniform(-eta, eta)
        th = new_th
        for i in range(n):
            xs[i] = (xs[i] + v * math.cos(th[i])) % L
            ys[i] = (ys[i] + v * math.sin(th[i])) % L
        phi = order_parameter(th)
        if record_first_above is not None and first_above is None \
                and phi > record_first_above:
            first_above = step + 1
        if step >= burn:
            phi_sum += phi
            phi_cnt += 1
            if step % 10 == 0:
                counts = [0] * 16
                for i in range(n):
                    bx = min(3, int(xs[i] / L * 4))
                    by = min(3, int(ys[i] / L * 4))
                    counts[by * 4 + bx] += 1
                block_var_sum += statistics.pvariance(counts)
                block_cnt += 1
    return {
        "phi": phi_sum / phi_cnt if phi_cnt else order_parameter(th),
        "first_above": first_above,
        "block_var": block_var_sum / block_cnt if block_cnt else 0.0,
    }


def sweep(label, reps=16, **kw):
    phis = []
    for r in range(reps):
        res = run(seed=1000 + r, **kw)
        phis.append(res["phi"])
    mean = statistics.mean(phis)
    med = statistics.median(phis)
    se = statistics.stdev(phis) / math.sqrt(reps) if reps > 1 else 0.0
    print(f"{label}: phi_mean={mean:.4f} se={se:.4f} phi_median={med:.4f} "
          f"med/mean={med/mean:.3f} min={min(phis):.3f} max={max(phis):.3f}",
          flush=True)
    return phis


def main():
    for eta in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
        sweep(f"eta={eta}", eta=eta)
    sweep("control none", align="none", eta=0.0)
    sweep("global eta=2.0", align="global", eta=2.0)
    sweep("global eta=1.0", align="global", eta=1.0)
    sweep("rho0.25 eta=1.0", L=40.0, eta=1.0)
    sweep("rho0.25 eta=0.5", L=40.0, eta=0.5)


if __name__ == "__main__":
    main()
